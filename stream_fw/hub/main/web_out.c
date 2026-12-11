#include "web_out.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sdkconfig.h"

#if CONFIG_HUB_OUT_WIFI_AP
#include "ble_proto.h"
#include "esp_http_server.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <unistd.h>

extern const char page_start[] asm("_binary_ecg_monitor_html_start");
extern const char page_end[] asm("_binary_ecg_monitor_html_end");

#define N_ALERTS 20  // replayed to a new client
#define N_BEATS 60
#define MAX_FDS 8

#define FRAME (1 + BP_STATUS_LEN)  // type byte + the longest packet
typedef struct {
    int fd;                                  // one client, or -1 = every WebSocket client
    uint8_t n;                               // frames
    uint8_t len[1 + N_ALERTS + N_BEATS];
    uint8_t data[][FRAME];                   // n of them (allocated to size)
} job_t;

static job_t *new_job(int fd, int n)
{
    job_t *j = malloc(sizeof(job_t) + (size_t)n * FRAME);
    if (j) {
        j->fd = fd;
        j->n = 0;
    }
    return j;
}

static httpd_handle_t s_srv;
static portMUX_TYPE s_mux = portMUX_INITIALIZER_UNLOCKED;
static uint8_t s_status[FRAME], s_alerts[N_ALERTS][FRAME], s_beats[N_BEATS][FRAME];
static uint32_t s_na, s_nb;
// every frame, numbered, for /poll (plain HTTP, 1 request a second: works with any browser or network stack)
#define N_RING 256
static uint8_t s_ring[N_RING][FRAME];
static uint32_t s_seq;  // frames pushed so far; frame k is s_ring[(k - 1) % N_RING]
static volatile uint32_t s_polls;
static bool s_have_status;
static volatile uint32_t s_sent, s_failed;
static volatile int s_clients;

// WebSocket clients, tracked here (added at the handshake, removed when their socket closes or a send fails)
static int s_fds[MAX_FDS];
static int s_nfds;
static volatile uint32_t s_jobs, s_errs_shown;

static void drop_fd(int fd)
{
    for (int i = 0; i < s_nfds; i++)
        if (s_fds[i] == fd) {
            s_fds[i] = s_fds[--s_nfds];
            break;
        }
    s_clients = s_nfds;
}

// runs in the server task: send the job's frames to one client (fd) or to every WebSocket client (fd -1)
static void send_job(void *arg)
{
    job_t *j = arg;
    s_jobs++;
    for (int i = 0; i < s_nfds; i++) {
        int fd = s_fds[i];
        if (j->fd >= 0 && fd != j->fd) continue;
        for (int k = 0; k < j->n; k++) {
            httpd_ws_frame_t f = {.final = true, .type = HTTPD_WS_TYPE_BINARY, .payload = j->data[k], .len = j->len[k]};
            esp_err_t r = httpd_ws_send_frame_async(s_srv, fd, &f);
            if (r == ESP_OK) {
                s_sent++;
            } else {
                s_failed++;
                if (s_errs_shown++ < 10) printf("EVT,web,send_error,fd=%d,err=0x%x\n", fd, r);
                drop_fd(fd);  // the client is gone or stuck: it reconnects by itself
                i--;
                break;
            }
        }
    }
    free(j);
}

// a socket closed (page closed, phone left the hotspot): forget it, then close it (close_fn must)
static void on_close(httpd_handle_t hd, int fd)
{
    drop_fd(fd);
    close(fd);
}

static void queue(job_t *j)
{
    esp_err_t r = s_srv ? httpd_queue_work(s_srv, send_job, j) : ESP_FAIL;
    if (r != ESP_OK) {
        s_failed++;
        if (s_errs_shown++ < 10) printf("EVT,web,queue_error,0x%x\n", r);
        free(j);
    }
}

static void push(char kind, const uint8_t *p, int len)
{
    uint8_t fr[FRAME];
    fr[0] = (uint8_t)kind;
    memcpy(fr + 1, p, len);
    taskENTER_CRITICAL(&s_mux);
    if (kind == 'S') {
        memcpy(s_status, fr, 1 + len);
        s_have_status = true;
    } else if (kind == 'A') {
        memcpy(s_alerts[s_na++ % N_ALERTS], fr, 1 + len);
    } else if (kind == 'B') {
        memcpy(s_beats[s_nb++ % N_BEATS], fr, 1 + len);
    }  // 'M' (models, once a second): only the ring; the next one comes within a second
    memcpy(s_ring[s_seq++ % N_RING], fr, 1 + len);
    taskEXIT_CRITICAL(&s_mux);
    if (!s_srv || !s_clients) return;  // nobody listening (s_clients is refreshed by every job and connect)
    job_t *j = new_job(-1, 1);
    if (!j) {
        s_failed++;
        return;
    }
    j->n = 1;
    j->len[0] = 1 + len;
    memcpy(j->data[0], fr, 1 + len);
    queue(j);
}

// a new client gets the picture so far: the last status, alerts and beats, oldest first
static void replay(int fd)
{
    job_t *j = new_job(fd, 1 + N_ALERTS + N_BEATS);
    if (!j) return;
    taskENTER_CRITICAL(&s_mux);
    if (s_have_status) {
        j->len[j->n] = 1 + BP_STATUS_LEN;
        memcpy(j->data[j->n++], s_status, 1 + BP_STATUS_LEN);
    }
    for (uint32_t i = s_na > N_ALERTS ? s_na - N_ALERTS : 0; i < s_na; i++) {
        j->len[j->n] = 1 + BP_ALERT_LEN;
        memcpy(j->data[j->n++], s_alerts[i % N_ALERTS], 1 + BP_ALERT_LEN);
    }
    for (uint32_t i = s_nb > N_BEATS ? s_nb - N_BEATS : 0; i < s_nb; i++) {
        j->len[j->n] = 1 + BP_BEAT_LEN;
        memcpy(j->data[j->n++], s_beats[i % N_BEATS], 1 + BP_BEAT_LEN);
    }
    taskEXIT_CRITICAL(&s_mux);
    queue(j);
}

static int frame_len(uint8_t kind)
{
    return kind == 'S' ? BP_STATUS_LEN : kind == 'A' ? BP_ALERT_LEN : kind == 'M' ? BP_MODELS_LEN : BP_BEAT_LEN;
}

// GET /poll?s=<last seq seen>  ->  u32 seq now (little-endian), then frames (type byte + packet) newer than s.
// s=0 (a page that just opened): the last status, alerts and beats instead.
static esp_err_t poll_get(httpd_req_t *req)
{
    char q[32], v[16];
    uint32_t since = 0;
    if (httpd_req_get_url_query_str(req, q, sizeof q) == ESP_OK && httpd_query_key_value(q, "s", v, sizeof v) == ESP_OK)
        since = (uint32_t)strtoul(v, NULL, 10);
    static uint8_t out[4 + (N_RING + 1 + N_ALERTS + N_BEATS) * FRAME];  // server task only: one request at a time
    int k = 4;
    taskENTER_CRITICAL(&s_mux);
    uint32_t now = s_seq;
    if (since == 0 || since > now || now - since > N_RING) {
        if (s_have_status) {
            memcpy(out + k, s_status, 1 + BP_STATUS_LEN);
            k += 1 + BP_STATUS_LEN;
        }
        for (uint32_t i = s_na > N_ALERTS ? s_na - N_ALERTS : 0; i < s_na; i++) {
            memcpy(out + k, s_alerts[i % N_ALERTS], 1 + BP_ALERT_LEN);
            k += 1 + BP_ALERT_LEN;
        }
        for (uint32_t i = s_nb > N_BEATS ? s_nb - N_BEATS : 0; i < s_nb; i++) {
            memcpy(out + k, s_beats[i % N_BEATS], 1 + BP_BEAT_LEN);
            k += 1 + BP_BEAT_LEN;
        }
    } else {
        for (uint32_t i = since; i < now; i++) {
            const uint8_t *f = s_ring[i % N_RING];
            int n = 1 + frame_len(f[0]);
            memcpy(out + k, f, n);
            k += n;
        }
    }
    taskEXIT_CRITICAL(&s_mux);
    out[0] = (uint8_t)now;
    out[1] = (uint8_t)(now >> 8);
    out[2] = (uint8_t)(now >> 16);
    out[3] = (uint8_t)(now >> 24);
    if (s_polls++ == 0 || since == 0) printf("EVT,web,poll,fd=%d,since=%u\n", httpd_req_to_sockfd(req), (unsigned)since);
    s_sent += 1;
    httpd_resp_set_type(req, "application/octet-stream");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    return httpd_resp_send(req, (const char *)out, k);
}

static esp_err_t page_get(httpd_req_t *req)
{
    printf("EVT,web,page,fd=%d\n", httpd_req_to_sockfd(req));
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    httpd_resp_set_hdr(req, "Cache-Control", "no-cache");
    return httpd_resp_send(req, page_start, page_end - page_start - 1);  // EMBED_TXTFILES adds a 0 byte
}

static esp_err_t ws_handler(httpd_req_t *req)
{
    if (req->method == HTTP_GET) {  // handshake done: a new client
        int fd = httpd_req_to_sockfd(req);
        bool known = false;
        for (int i = 0; i < s_nfds; i++) known |= s_fds[i] == fd;
        if (!known && s_nfds < MAX_FDS) s_fds[s_nfds++] = fd;
        s_clients = s_nfds;
        printf("EVT,web,client,fd=%d,clients=%d\n", fd, s_nfds);
        replay(fd);
        return ESP_OK;
    }
    httpd_ws_frame_t f = {0};  // the page sends nothing that matters: read and drop
    uint8_t buf[64];
    if (httpd_ws_recv_frame(req, &f, 0) != ESP_OK) return ESP_FAIL;
    if (f.len && f.len <= sizeof buf) {
        f.payload = buf;
        httpd_ws_recv_frame(req, &f, f.len);
    }
    return ESP_OK;
}

// anything else the browser asks for (diagnostics: shows a wrong path, e.g. a WebSocket that misses /ws)
static esp_err_t not_found(httpd_req_t *req, httpd_err_code_t err)
{
    printf("EVT,web,404,%s\n", req->uri);
    httpd_resp_send_err(req, HTTPD_404_NOT_FOUND, "not found");
    return ESP_FAIL;
}

void web_out_start(void)
{
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.max_open_sockets = 7;
    cfg.lru_purge_enable = true;
    cfg.core_id = 0;  // core 1 is the signal processing
    cfg.close_fn = on_close;
    if (httpd_start(&s_srv, &cfg) != ESP_OK) {
        printf("EVT,web,server_error\n");
        s_srv = NULL;
        return;
    }
    static const httpd_uri_t page = {.uri = "/", .method = HTTP_GET, .handler = page_get};
    static const httpd_uri_t ws = {.uri = "/ws", .method = HTTP_GET, .handler = ws_handler, .is_websocket = true};
    httpd_register_uri_handler(s_srv, &page);
    static const httpd_uri_t poll = {.uri = "/poll", .method = HTTP_GET, .handler = poll_get};
    httpd_register_uri_handler(s_srv, &ws);
    httpd_register_uri_handler(s_srv, &poll);
    httpd_register_err_handler(s_srv, HTTPD_404_NOT_FOUND, not_found);
    printf("EVT,web,hotspot,ssid=%s,url=http://192.168.4.1/\n", CONFIG_HUB_AP_SSID);
}

void web_out_status(const uint8_t *p) { push('S', p, BP_STATUS_LEN); }
void web_out_alert(const uint8_t *p) { push('A', p, BP_ALERT_LEN); }
void web_out_beat(const uint8_t *p) { push('B', p, BP_BEAT_LEN); }
void web_out_models(const uint8_t *p) { push('M', p, BP_MODELS_LEN); }
void web_out_counts(uint32_t *sent, uint32_t *failed, int *clients)
{
    *sent = s_sent;
    *failed = s_failed;
    *clients = s_clients;
    static uint32_t last_polls;
    if (s_polls != last_polls) *clients += 1;  // a page polled in the last 10 s (counted as one client)
    last_polls = s_polls;
    static uint32_t last_jobs;
    if (s_clients && s_jobs == last_jobs) printf("EVT,web,no_jobs_run (queue_work not running?)\n");
    last_jobs = s_jobs;
}

#else

void web_out_start(void) {}
void web_out_status(const uint8_t *p) {}
void web_out_alert(const uint8_t *p) {}
void web_out_beat(const uint8_t *p) {}
void web_out_models(const uint8_t *p) {}
void web_out_counts(uint32_t *sent, uint32_t *failed, int *clients)
{
    *sent = *failed = 0;
    *clients = 0;
}
#endif
