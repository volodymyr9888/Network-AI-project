import errno
import io
import unittest
from telemetry_stream import follow_lines


class TelemetryTests(unittest.TestCase):
    def test_wsl_error_reopens_at_last_complete_line(self):
        class Failing(io.BytesIO):
            def readline(self):
                if self.tell()>0: raise OSError(errno.ENODATA,'No data available')
                return super().readline()
        opened=[]; statuses=[]
        def opener(*args):
            stream=Failing(b'first\nsecond\n') if not opened else io.BytesIO(b'first\nsecond\n')
            opened.append(stream)
            return stream
        reader=follow_lines('unused',statuses.append,opener,lambda _:None)
        self.assertEqual(next(reader),'first\n')
        self.assertEqual(next(reader),'second\n')
        self.assertEqual(len(opened),2)
        self.assertIsNone(statuses[-1])
        reader.close()

    def test_partial_line_waits_without_skipping_bytes(self):
        stream=io.BytesIO(b'first\npart')
        def pause(_):
            stream.seek(0,2);stream.write(b'ial\n')
        reader=follow_lines('unused',opener=lambda *args:stream,pause=pause)
        self.assertEqual(next(reader),'first\n')
        self.assertEqual(next(reader),'partial\n')
        reader.close()

    def test_permissions_error_is_not_hidden(self):
        def opener(*args):raise PermissionError(errno.EACCES,'denied')
        with self.assertRaises(PermissionError):next(follow_lines('unused',opener=opener))
