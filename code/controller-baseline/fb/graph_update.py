"""CUDA-graph wrapper for Agent.update.

The warm-up calls are deliberate real optimizer steps.  They initialize Adam's
state and CUDA allocations before capture, so a graphed run starts after
``warmup + 1`` updates (the capture itself also executes one update).
"""
import torch


class GraphedUpdate:
    """Replay a fixed-shape fp32 Agent.update; BatchNorm and target updates run in the graph."""
    def __init__(self, agent, tb_example, eb_example, n_online, warmup=3):
        a = agent.a
        assert str(a.device).startswith("cuda") and torch.cuda.is_available(), "--graph requires CUDA"
        assert a.amp == "none" and not a.compile, "--graph cannot be combined with --amp or --compile"
        self.agent, self.n_online = agent, n_online
        self.tb = {k: torch.empty_like(v, device=a.device) for k, v in tb_example.items()}
        self.eb = {k: torch.empty_like(v, device=a.device) for k, v in eb_example.items()}
        self._shapes = ({k: (tuple(v.shape), v.dtype) for k, v in self.tb.items()},
                        {k: (tuple(v.shape), v.dtype) for k, v in self.eb.items()})
        self.noise = {k: torch.empty_like(v) for k, v in agent.draw_noise(len(self.tb["obs"]), n_online).items()}
        self._copy(self.tb, tb_example); self._copy(self.eb, eb_example)
        self._draw_noise()
        agent.set_capturable_adam()
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                self._draw_noise(); agent.update(self.tb, self.eb, n_online, self.noise)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        self._draw_noise()
        with torch.cuda.graph(self.graph):
            self.metrics = agent.update(self.tb, self.eb, n_online, self.noise)

    @staticmethod
    def _copy(dst, src):
        for k, v in dst.items():
            assert tuple(src[k].shape) == tuple(v.shape) and src[k].dtype == v.dtype, (k, src[k].shape, v.shape)
            v.copy_(src[k], non_blocking=True)

    def _draw_noise(self):
        fresh = self.agent.draw_noise(len(self.tb["obs"]), self.n_online)
        self._copy(self.noise, fresh)

    def replay(self, tb, eb, noise=None):
        """Replay with optional explicit noise (primarily for eager/graph equivalence tests)."""
        self._copy(self.tb, tb); self._copy(self.eb, eb)
        if noise is None:
            self._draw_noise()
        else:
            self._copy(self.noise, noise)
        self.graph.replay()
        return {k: v.clone() for k, v in self.metrics.items()}

    def __call__(self, tb, eb):
        return self.replay(tb, eb)
