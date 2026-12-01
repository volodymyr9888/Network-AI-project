"""Tail complete ASCII telemetry lines, recovering transient WSL filesystem errors."""
import errno
import time

RETRYABLE = {errno.ENODATA, errno.EIO, errno.EINTR, errno.EAGAIN, errno.ESTALE}


def follow_lines(path, status=lambda message: None, opener=open, pause=time.sleep):
    offset = 0
    stream = None
    failures = 0
    try:
        while True:
            try:
                if stream is None:
                    stream = opener(path, 'rb')
                stream.seek(offset)
                raw = stream.readline()
            except OSError as exc:
                if exc.errno not in RETRYABLE:
                    raise
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
                stream = None
                failures += 1
                status(f'Dočasná chyba telemetrie; opakujem čítanie ({failures}).')
                pause(min(2, .1 * failures))
                continue
            if failures:
                failures = 0
                status(None)
            if not raw.endswith(b'\n'):
                pause(.05)
                continue
            offset += len(raw)
            yield raw.decode('ascii')
    finally:
        if stream is not None:
            stream.close()
