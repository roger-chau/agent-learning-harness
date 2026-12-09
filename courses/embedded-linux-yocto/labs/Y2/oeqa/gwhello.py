# Lab Y2: a runtime test for testimage. Copy it to <your layer>/lib/oeqa/runtime/cases/gwhello.py and add
# "gwhello" to TEST_SUITES. testimage boots the image in QEMU and runs this over SSH.
from oeqa.core.decorator.depends import OETestDepends
from oeqa.runtime.case import OERuntimeTestCase


class GwHelloTest(OERuntimeTestCase):

    @OETestDepends(['ssh.SSHTest.test_ssh'])
    def test_gwhello_runs(self):
        status, output = self.target.run('gwhello')
        self.assertEqual(status, 0, msg='gwhello failed: %s' % output)
        # TODO: assert that the output shows version 2.0 and the product layer's patch
