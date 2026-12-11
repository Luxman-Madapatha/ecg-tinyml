// PC check of the learned irregular-rhythm model in rhythm.c: reads "n rr_s cls" lines, runs rh_beat() with
// the learned model on, prints every AF event as "n,AF_START" / "n,AF_END". Used by training/18_rhythm_ml.py.
//   rhythm_check beats.txt z enter exit
#include <stdio.h>
#include <stdlib.h>

#include "rhythm.h"

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "usage: rhythm_check beats.txt z enter exit\n");
        return 2;
    }
    rh_config_t c;
    rh_default_config(&c);
    if (!rh_set_ml(&c, true)) {
        fprintf(stderr, "no learned model in rhythm_ml_model.h\n");
        return 1;
    }
    c.af_ml_z = (float)atof(argv[2]);
    c.af_enter = atoi(argv[3]);
    c.af_exit = atoi(argv[4]);
    rh_state_t r;
    rh_init(&r, &c);
    FILE *fp = fopen(argv[1], "r");
    if (!fp) {
        perror(argv[1]);
        return 1;
    }
    unsigned long n;
    double rr;
    int cls, ev[RH_MAX_EV];
    float val[RH_MAX_EV];
    while (fscanf(fp, "%lu %lf %d", &n, &rr, &cls) == 3) {
        int k = rh_beat(&r, (uint32_t)n, (float)rr, cls, false, 0, ev, val);
        for (int i = 0; i < k; i++)
            if (ev[i] == RH_EV_AF_START || ev[i] == RH_EV_AF_END) printf("%lu,%s\n", n, rh_event_name(ev[i]));
    }
    fclose(fp);
    return 0;
}
