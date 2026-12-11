# ecg_packet.h lives in generator/, so the Python and C packet layouts come from one place.
idf_component_register(SRCS "beat_image.c" "espnow_link.c"
                       INCLUDE_DIRS "." "../../../generator"
                       REQUIRES esp_wifi esp_netif esp_event nvs_flash)
