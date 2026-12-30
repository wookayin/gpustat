import os
import sys
import pytest

from gpustat import util


def test_safecall():

    def _success():
        return 42

    def _error():
        raise FileNotFoundError("oops")

    assert util.safecall(_success, error_value=None) == 42
    assert util.safecall(_error, error_value=-1) == -1

    with pytest.raises(FileNotFoundError):
        # not catched because exc_types does not match
        assert util.safecall(_error, exc_types=ValueError, error_value=-1)

    assert util.safecall(_error, error_value=-1,
                         exc_types=FileNotFoundError) == -1
    assert util.safecall(_error, error_value=-1,
                         exc_types=(FileNotFoundError, OSError)) == -1


def test_prettify_commandline_control_characters():
    pretty = util.prettify_commandline(
        ['/usr/bin/py\tthon', '-c', 'import time\r\ntime.sleep(9)', '\x1b[2J'])
    command = os.path.join(os.path.dirname('/usr/bin/py thon'), 'py thon')
    assert pretty == command + ' -c import time  time.sleep(9)  [2J'


if __name__ == '__main__':
    sys.exit(pytest.main(["-s", "-v"] + sys.argv))
