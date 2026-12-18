"""Mirror everything printed (including tracebacks) into logs/<name>.log."""
import contextlib
import sys
import traceback
from collections.abc import Iterator
from datetime import datetime

from agent.calllog import PROJECT_ROOT


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


@contextlib.contextmanager
def tee_to_log(name: str, header: str = "") -> Iterator[None]:
    """Inside the with block, print also goes to logs/<name>.log; on an error the traceback goes there too, then exit."""
    log_path = PROJECT_ROOT / "logs" / f"{name}.log"
    log_path.parent.mkdir(exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f, contextlib.redirect_stdout(_Tee(sys.stdout, f)):
        print(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {header} =====")
        try:
            yield
        except Exception:  # noqa: BLE001 log any error, then exit as usual
            print(traceback.format_exc())
            sys.exit(1)
