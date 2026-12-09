# Lab Y3: a runtime test that the root filesystem really is read-only. Copy it to
# <your layer>/lib/oeqa/runtime/cases/readonly.py and add "readonly" to TEST_SUITES.
from oeqa.core.decorator.depends import OETestDepends
from oeqa.runtime.case import OERuntimeTestCase


class ReadOnlyTest(OERuntimeTestCase):

    @OETestDepends(['ssh.SSHTest.test_ssh'])
    def test_root_is_read_only(self):
        status, output = self.target.run('touch /gw-probe')
        self.assertNotEqual(status, 0, msg='wrote to / on a read-only image: %s' % output)
        # TODO: also check how / is mounted, from /proc/mounts, and that /var/volatile is writable
