import time
from contextlib import contextmanager

from src.common import A, config, load, require, save


class Deadline(RuntimeError):
    pass


class Budget:
    def __init__(self, path=A / "budget.json", clock=time.monotonic, settings=None):
        self.path, self.clock = path, clock
        cfg = settings or config("cuda5")
        self.limit = min(21600, cfg["budget"])
        self.reserve = max(2700, cfg["reserve"])
        self.plan = cfg["seconds"]
        self.log = load(path) if path.exists() else []
        require(
            all(ev["seconds"] >= 0 and ev["cap"] > 0 for ev in self.log), "Повреждён журнал GPU"
        )
        for event in self.log:
            if event["status"] == "active":
                event.update(status="interrupted", seconds=event["cap"])
                save(path, self.log)

    @property
    def spent(self):
        return sum(e["seconds"] for e in self.log)

    def used(self, stage):
        return sum(e["seconds"] for e in self.log if e["stage"] == stage)

    def available(self, final=0):
        return self.limit - self.spent - max(self.reserve, 1.2 * final)

    def fits(self, estimate, final=0):
        return 1.2 * estimate <= self.available(final)

    def allocation(self, stage, final=0):
        """Неиспользованное время прошедших этапов доступно последующим."""
        prior = list(self.plan)[: list(self.plan).index(stage)]
        remaining = self.plan[stage] - self.used(stage)
        carry = sum(self.plan[s] - self.used(s) for s in prior)
        return min(self.available(final), max(0, remaining + carry))

    @contextmanager
    def stage(self, stage, run, cap, sync=lambda: None, final=0):
        limit = self.limit - self.spent if stage == "E6" else self.available(final)
        cap = min(cap, limit)
        if cap <= 0:
            raise Deadline("Исчерпан бюджет " + stage)
        event = dict(stage=stage, run=run, cap=cap, seconds=0.0, status="active", utc=time.time())
        self.log.append(event)
        save(self.path, self.log)
        start = last = self.clock()

        def tick(margin=0):
            nonlocal last
            now = self.clock()
            event["seconds"] = now - start
            if now - last >= 10:
                save(self.path, self.log)
                last = now
            if now - start + margin >= cap:
                raise Deadline(f"Лимит {stage} ({cap:.1f} с)")

        try:
            yield tick
            sync()
            tick()
            event["status"] = "ok"
        except BaseException:
            event["status"] = "failed"
            raise
        finally:
            try:
                sync()
            finally:
                event["seconds"] = self.clock() - start
                save(self.path, self.log)
