# Lab Y0: a Linux system by hand. The steps are on the lab page in Groundwork.
#
#   make initramfs   pack initramfs.cpio.gz from initramfs.list with the kernel's gen_init_cpio (no root needed)
#   make boot        boot it in QEMU and use it (Ctrl-A then X quits QEMU)
#   make check       check the artefacts, boot without a display and time it; writes results.json
#   make submit      send results.json to your local Groundwork

PY         ?= python3
KERNEL_DIR ?= $(HOME)/y0/linux
KERNEL     ?= $(KERNEL_DIR)/arch/arm64/boot/Image
QEMU       ?= qemu-system-aarch64
APPEND     ?= console=ttyAMA0 rdinit=/init panic=-1
GROUNDWORK ?= http://127.0.0.1:8765

.PHONY: initramfs boot check submit clean
initramfs: initramfs.list init busybox
	$(KERNEL_DIR)/usr/gen_init_cpio initramfs.list | gzip -9 > initramfs.cpio.gz
	@ls -l initramfs.cpio.gz

boot: initramfs.cpio.gz
	$(QEMU) -M virt -cpu cortex-a57 -m 512 -nographic -no-reboot -kernel $(KERNEL) -initrd initramfs.cpio.gz -append "$(APPEND)"

check:
	$(PY) check.py --kernel $(KERNEL) --initramfs initramfs.cpio.gz --qemu $(QEMU)

submit: results.json
	$(PY) ../submit.py results.json --server $(GROUNDWORK)

clean:
	rm -f initramfs.cpio.gz results.json boot.log
