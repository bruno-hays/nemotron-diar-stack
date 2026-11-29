"""Two copies of Nemotron 3 Diarization with complementary memories: up to 14 speakers, no training.

The model has 8 output channels, sorted by order of arrival, and keeps no speaker identity: a channel is the
position of a voice in its speaker cache. Editing the cache edits the labels. So:

1. One copy (A) walks the stream as usual until an 8th speaker has spoken for FORK_MIN_S.
2. Its streaming state is copied. Copy B keeps in its memory (speaker cache and FIFO) only the frames of the
   speakers beyond the first 7, moved to its first channels; copy A keeps only the frames of speakers 1 to 7.
3. From then on both copies read every chunk. After each step each copy erases from its memory the frames it
   gave to a voice that is not its own, so such a voice never settles in one of its channels. In copy A,
   channel 8 therefore never belongs to anyone and keeps catching voices that are not among its 7.
4. A new channel of copy B is accepted as a new speaker unless more than ALIAS_SHARE of its active frames are
   frames where copy A hears one of its own speakers (then it is a speaker of A heard by B).
5. When a channel of A and a channel of B are active together on more than DUP_SHARE of the less active one,
   they are taken to be the same voice: the copy with the higher mean probability keeps the speech and the
   other forgets those frames.

Output: 7 channels from A and up to 7 from B, in order of arrival. Recordings where no 8th speaker appears
get exactly the output of one model. After the fork each step costs two forward passes.
"""

import copy

import numpy as np
import torch

GROUP = 7  # speakers kept by copy A; copy B keeps as many
FORK_MIN_S = 1.0  # activity of channel 8 (10 ms frames, in seconds) that starts copy B
NEW_MIN_S = 0.5  # activity in one chunk for a new channel of copy B to be considered
ALIAS_SHARE = 0.5
DUP_SHARE = 0.7
THR = 0.5
ENC = 8  # 10 ms output frames per 80 ms memory frame
OUT_S = 0.01


def _features(model, audio: np.ndarray):
    x = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0).to(model.device)
    n = torch.tensor([x.shape[1]], device=model.device)
    feats, feat_len = model.process_signal(audio_signal=x, audio_signal_length=n)
    return feats[:, :, : int(feat_len.max())], feat_len


def _drop_tail_frames(state, mask10: torch.Tensor):
    """Forget the memory frames of the chunk just processed that `mask10` (its 10 ms frames) marks. Only the
    part of the chunk still in the FIFO is reachable."""
    n = mask10.shape[0] // ENC
    m = mask10[: n * ENC].view(n, ENC).float().mean(1) > 0.5
    f = state.fifo.shape[1]
    n = min(n, f)
    keep = torch.ones(f, dtype=torch.bool, device=mask10.device)
    keep[f - n :] = ~m[m.shape[0] - n :]
    state.fifo, state.fifo_preds = state.fifo[:, keep], state.fifo_preds[:, keep]
    return state


def _keep_only(state, kept: list[int], n_spk: int):
    """Drop from the memory every frame whose dominant speaker is not in `kept`; move `kept` to channels 0.."""
    order = kept + [k for k in range(n_spk) if k not in kept]
    for emb, preds in (("spkcache", "spkcache_preds"), ("fifo", "fifo_preds")):
        p = getattr(state, preds)
        if p is None or p.shape[1] == 0:
            continue
        top, dom = p[0].max(-1)
        mine = torch.zeros(n_spk, dtype=torch.bool, device=p.device)
        mine[kept] = True
        keep = (top <= THR) | mine[dom]
        setattr(state, emb, getattr(state, emb)[:, keep])
        setattr(state, preds, p[:, keep][:, :, order])
    return state


@torch.inference_mode()
def single_walk(model, audio: np.ndarray) -> np.ndarray:
    """One model, streamed: speaker probabilities (10 ms frames, 8)."""
    sm = model.sortformer_modules
    feats, feat_len = _features(model, audio)
    state = sm.init_streaming_state(batch_size=1, async_streaming=False, device=model.device)
    total = torch.zeros((1, 0, sm.n_spk), device=model.device)
    offset = torch.zeros((1,), dtype=torch.long, device=model.device)
    for _, chunk, lengths, lo, ro in sm.streaming_feat_loader(feat_seq=feats, feat_seq_length=feat_len,
                                                              feat_seq_offset=offset):
        state, total = model.forward_streaming_step(processed_signal=chunk, processed_signal_length=lengths,
                                                    streaming_state=state, total_preds=total,
                                                    left_offset=lo, right_offset=ro)
    n = -(-feats.shape[2] // model.output_subsampling_factor)
    return total[0, :n].float().cpu().numpy()


@torch.inference_mode()
def stacked_walk(model, audio: np.ndarray, info: dict | None = None) -> np.ndarray:
    """Two copies, streamed: speaker probabilities (10 ms frames, 14)."""
    sm = model.sortformer_modules
    n_spk, dev, group = sm.n_spk, model.device, GROUP
    feats, feat_len = _features(model, audio)
    a = sm.init_streaming_state(batch_size=1, async_streaming=False, device=dev)
    b = tot_b = None
    tot_a = torch.zeros((1, 0, n_spk), device=dev)
    width = 2 * group
    out, known_b, dups, fork_at = [], 0, 0, None
    offset = torch.zeros((1,), dtype=torch.long, device=dev)
    for _, chunk, lengths, lo, ro in sm.streaming_feat_loader(feat_seq=feats, feat_seq_length=feat_len,
                                                              feat_seq_offset=offset):
        kw = {"processed_signal": chunk, "processed_signal_length": lengths, "left_offset": lo, "right_offset": ro}
        prev = tot_a.shape[1]
        a, tot_a = model.forward_streaming_step(streaming_state=a, total_preds=tot_a, **kw)
        pa = tot_a[0, prev:]
        if b is None:  # one model until an 8th speaker has spoken
            out.append(torch.nn.functional.pad(pa, (0, width - n_spk)))
            late = (tot_a[0, :, group:] > THR).sum(0) * OUT_S
            if late.max() >= FORK_MIN_S:
                late_slots = [group + k for k in range(n_spk - group) if late[k] >= NEW_MIN_S]
                b = _keep_only(copy.deepcopy(a), late_slots, n_spk)
                a = _keep_only(a, list(range(group)), n_spk)
                known_b, fork_at = len(late_slots), prev * OUT_S
                tot_b = torch.zeros_like(tot_a)
            continue
        b, tot_b = model.forward_streaming_step(streaming_state=b, total_preds=tot_b, **kw)
        pb = tot_b[0, prev:]
        early = pa[:, :group].max(-1).values > THR
        kept = list(range(known_b))
        for j in range(known_b, n_spk):  # new channels of B: new late speaker, or a speaker of A heard by B
            act = pb[:, j] > THR
            if act.sum() * OUT_S < NEW_MIN_S:
                continue
            if early[act].float().mean() <= ALIAS_SHARE and len(kept) < group:
                kept.append(j)
        o = torch.zeros((pa.shape[0], width), device=dev)
        o[:, :group] = pa[:, :group]
        for g, j in enumerate(kept):
            o[:, group + g] = pb[:, j]
        for g, j in enumerate(kept):  # same voice claimed by both copies: the more confident one keeps it
            for e in range(group):
                ae, bj = pa[:, e] > THR, pb[:, j] > THR
                both = ae & bj
                if both.sum() * OUT_S < NEW_MIN_S or both.sum() < DUP_SHARE * min(ae.sum(), bj.sum()):
                    continue
                if pa[both, e].mean() >= pb[both, j].mean():
                    o[both, group + g] = 0
                    b = _drop_tail_frames(b, both)
                else:
                    o[both, e] = 0
                    a = _drop_tail_frames(a, both)
                dups += 1
        out.append(o)
        known_b = len(kept)
        a = _keep_only(a, list(range(group)), n_spk)
        b = _keep_only(b, kept, n_spk)
    if info is not None:
        info.update(fork_s=fork_at, late_speakers=known_b, dups=dups)
    return torch.cat(out).float().cpu().numpy()
