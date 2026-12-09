/* Lab Y4: gwcalc prints the CRC-32 of each argument, computed with zlib, and the zlib version it ran with. */
#include <stdio.h>
#include <string.h>
#include <zlib.h>

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: gwcalc STRING...\n");
        return 2;
    }
    for (int i = 1; i < argc; i++) {
        uLong crc = crc32(0L, Z_NULL, 0);
        crc = crc32(crc, (const Bytef *)argv[i], (uInt)strlen(argv[i]));
        printf("%08lx  %s\n", crc, argv[i]);
    }
    printf("zlib %s\n", zlibVersion());
    return 0;
}
