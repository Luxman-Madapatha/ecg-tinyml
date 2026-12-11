idf_component_register(SRCS "player_main.c"
                       INCLUDE_DIRS "."
                       REQUIRES ecg_dsp esp_partition esp_timer esp_driver_gptimer esp_driver_ledc
                                esp_driver_i2c esp_driver_gpio esp_driver_uart)
