idf_component_register(SRCS "node_main.c"
                       INCLUDE_DIRS "."
                       REQUIRES ecg_stream ecg_dsp ecg_common esp_partition esp_timer esp_driver_gptimer
                                esp_driver_gpio esp_driver_uart esp_wifi)
