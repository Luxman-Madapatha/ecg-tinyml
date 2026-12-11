idf_component_register(SRCS "hub_main.c" "ble_out.c" "web_out.c"
                       INCLUDE_DIRS "."
                       REQUIRES ecg_stream ecg_dsp ecg_common esp_timer esp_driver_uart esp_wifi esp_http_server bt
                       EMBED_TXTFILES "../../tools/ecg_monitor.html")
