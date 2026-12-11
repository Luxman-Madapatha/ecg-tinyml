// PC check of the shadow model: reads float32 feature rows (RF_FEATURES each) from a file, prints the
// class rf_predict() gives for each. Built and run by training/17_rf_shadow.py.
#include <stdio.h>

#include "rf_shadow.h"

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: rf_check features.bin\n");
        return 2;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        perror(argv[1]);
        return 1;
    }
    float f[RF_FEATURES], conf;
    while (fread(f, sizeof f, 1, fp) == 1) printf("%d\n", rf_predict(f, &conf));
    fclose(fp);
    return 0;
}
