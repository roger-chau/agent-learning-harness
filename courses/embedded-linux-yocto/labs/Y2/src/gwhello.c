/* Lab Y2: the program your recipes build. The Makefile passes the version in. */
#include <stdio.h>

#ifndef GWHELLO_VERSION
#define GWHELLO_VERSION "unknown"
#endif

int main(void)
{
    printf("gwhello %s: hello from your layer\n", GWHELLO_VERSION);
    return 0;
}
