# Lab Y2: honours CC, CFLAGS and LDFLAGS from the environment, as a cross build needs.
VERSION ?= 1.0

gwhello: gwhello.c
	$(CC) $(CFLAGS) -DGWHELLO_VERSION='"$(VERSION)"' $(LDFLAGS) -o $@ $<

clean:
	rm -f gwhello
