#include <stdio.h>

extern int koffient_crc_selftest(void);

int main(void) {
    int result = koffient_crc_selftest();
    printf("CRC32 IEEE probe: %s (%s, code=%d)\n",
           result > 0 ? "PASS" : "FAIL",
           result == 2 ? "ARM hardware" : "software", result);
    return result > 0 ? 0 : 1;
}
