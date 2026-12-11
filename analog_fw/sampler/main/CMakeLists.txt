idf_component_register(SRCS "sampler_main.c"
                       INCLUDE_DIRS "."
                       REQUIRES ecg_dsp esp_adc esp_timer esp_driver_gptimer esp_driver_gpio esp_driver_uart)
