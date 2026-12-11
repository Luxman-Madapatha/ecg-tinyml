idf_component_register(SRCS "node_main.c"
                       INCLUDE_DIRS "."
                       REQUIRES ecg_common esp_partition esp_timer esp_driver_gpio esp_driver_uart)
