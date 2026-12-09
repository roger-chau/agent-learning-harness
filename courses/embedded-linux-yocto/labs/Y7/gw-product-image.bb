# Lab Y7: the product image. Copy this file to meta-groundwork/recipes-gw/images/gw-product-image.bb.
SUMMARY = "Groundwork product image: read-only, small, tested"
LICENSE = "MIT"

inherit core-image

# What the product runs: your applications from Labs Y2 and Y4 and an SSH server for the tests. Nothing else.
IMAGE_INSTALL = "packagegroup-core-boot gwhello gwcalc"
IMAGE_FEATURES += "read-only-rootfs ssh-server-dropbear"

# TODO: the size budget. Build, run make check to measure, then find what is big and why it is there:
#   oe-pkgdata-util list-pkg-files -p <package>, and bitbake -g gw-product-image for who pulls it in.
# Leave the df test its 5 MiB of free space on /.

# The tests. testimage logs in as root without a password: allow that from configuration, never in this file
# (bitbake-config-build enable-fragment core/yocto/root-login-with-empty-password).
# readonly is Lab Y3's test (labs/Y3/oeqa/readonly.py, in your layer), gwhello Lab Y2's and gwcalc Lab Y4's.
TEST_SUITES = "ping ssh date df readonly gwhello gwcalc"
