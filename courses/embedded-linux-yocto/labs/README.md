# Yocto labs

Real builds on your own Linux machine, one lab per stage of *Yocto from First Principles*. Each lab page in
Groundwork explains the goal, what to predict and the targets. Each lab directory has a `check.py` that reads
facts from your build (files, `bitbake-getvar`, BitBake's own logs and test results), and a Makefile:

```
make check    # gather the facts, run the checks, write results.json
make submit   # record results.json in your local Groundwork (run `groundwork` first)
```

The checkers use only Python's standard library. Labs Y1–Y7 need the build environment sourced in the shell
you run them from (they use `BUILDDIR`, `bitbake` and `bitbake-getvar`).

## The machine

- Linux on x86-64 or arm64, a host distribution that Yocto 6.0 supports (see "Supported Linux Distributions"
  in the Reference Manual), or any distribution plus the buildtools tarball.
- Cores and memory: 8 cores and 16 GB of RAM build a minimal image in one to three hours; 32 GB is comfortable.
- Disk: 150 GB free. Downloads and shared state for a QEMU image take tens of gigabytes, and several labs build
  twice on purpose.
- The host packages listed in the Yocto Project Quick Build for your distribution, and QEMU comes from the
  build itself (`runqemu`). Lab Y0 also needs your distribution's aarch64 cross compiler and `qemu-system-aarch64`.

## Setting up a build (Yocto 6.0, Wrynose)

Poky is no longer a single repository from 6.0 on; `bitbake-setup` fetches BitBake, OpenEmbedded-Core and
meta-yocto and creates the build directory:

```
git clone -b 2.18 https://git.openembedded.org/bitbake
./bitbake/bin/bitbake-setup init poky-wrynose machine/qemuarm64 distro/poky
. <the path bitbake-setup prints>/build/init-build-env
bitbake core-image-minimal
```

On Scarthgap (5.0), which many vendor BSPs still use:

```
git clone -b scarthgap https://git.yoctoproject.org/poky
cd poky && . oe-init-build-env
echo 'MACHINE = "qemuarm64"' >> conf/local.conf
```

Keep `DL_DIR` and `SSTATE_DIR` outside the build directory (for example under `~/yocto-cache`) so that the
labs that start fresh builds can reuse them.

## Running images and tests in QEMU

Labs Y2–Y7 prove an image works with `testimage`, which boots it in QEMU and runs tests over SSH. Without root
on the build machine, use user-mode networking:

```
IMAGE_CLASSES += "testimage"
TEST_RUNQEMUPARAMS = "slirp"
EXTRA_IMAGE_FEATURES += "ssh-server-dropbear allow-empty-password empty-root-password allow-root-login"
```

The tests log in over SSH as root without a password, which needs an SSH server and those three development
features (the 6.0 template leaves them commented out; they replaced the old debug-tweaks). Never ship them. With slirp, testimage reaches the image through a forwarded port on 127.0.0.1, and the image sees the build
machine as 10.0.2.2. Results land in `tmp/log/oeqa/testresults.json`, which the checkers read.

| Lab | Part | What you do |
|---|---|---|
| Y0 | 0 | A kernel, a static BusyBox and an initramfs built by hand and booted in QEMU |
| Y1 | 2 | A first build, then predict exactly which tasks one change reruns |
| Y2 | 3 | Your own layer: a recipe, a bbappend with a patch, a version choice, a runtime test |
| Y3 | 5 | A read-only product image and wic layout under a size budget |
| Y4 | 6 | An SDK, an application built outside BitBake, and devtool |
| Y5 | 7 | A licence policy, the SBOM, the CVE report and reproducibility |
| Y6 | 8 | kas, shared state and hash equivalence, and a fresh build that reuses everything |
| Y7 | 9 | The product build: your own distro against size, boot-time, licence and test budgets |
