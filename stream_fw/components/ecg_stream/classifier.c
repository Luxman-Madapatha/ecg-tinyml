#include "classifier.h"
#include <stddef.h>

static const classifier_t *s_cls;
static int s_ready;

void classifier_register(const classifier_t *c) { s_cls = c; }

int classifier_start(void)
{
    s_ready = s_cls && s_cls->init && s_cls->run && s_cls->init() == 0;
    return s_ready ? 0 : -1;
}

const classifier_t *classifier_get(void) { return s_ready ? s_cls : NULL; }
