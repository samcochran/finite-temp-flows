import os
import tempfile

os.environ.setdefault("FTFLOWS_RESULTS", tempfile.mkdtemp(prefix="ftflows_test_"))
