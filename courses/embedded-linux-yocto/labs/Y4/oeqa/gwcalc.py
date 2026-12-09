# Lab Y4: a runtime test for gwcalc. Copy it to <your layer>/lib/oeqa/runtime/cases/gwcalc.py and add
# "gwcalc" to TEST_SUITES.
from oeqa.core.decorator.depends import OETestDepends
from oeqa.runtime.case import OERuntimeTestCase


class GwCalcTest(OERuntimeTestCase):

    @OETestDepends(['ssh.SSHTest.test_ssh'])
    def test_gwcalc_crc32(self):
        status, output = self.target.run('gwcalc hello groundwork')
        self.assertEqual(status, 0, msg='gwcalc failed: %s' % output)
        self.assertIn('3610a686  hello', output)
        self.assertIn('9539d98c  groundwork', output)
        # TODO: check that the zlib version gwcalc reports is the one in the image (see the zlib recipe's PV)
