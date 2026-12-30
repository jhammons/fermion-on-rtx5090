# Application email — FOUNDING RESEARCHER & ENGINEER
# To: careers@fermionresearch.com
# Status: READY — numbers from 0.3.46 re-runs (2026-12-30). Attach jhammons-resume-2026.pdf before sending.
# Their ask (careers page): "a link to something you have built, a few lines on the
# hardest model problem you have solved, and your CV or GitHub."

---

**Subject:** Founding Researcher & Engineer — infra/serving engineer who ran your stack end-to-end

Hi Manan,

I'm an infrastructure engineer — 15 years keeping production systems alive at Atlassian, SolarWinds, and Vectra AI, now consulting. AWS, Kubernetes, Elasticsearch at scale, disaster recovery, cost reduction. Off the clock I self-host everything (Nextcloud, Matrix, PeerTube, a small social network) — which makes me exactly the kind of person on-device, private AI is built for.

The work I want: the serving/deployment half of the Founding Researcher & Engineer role — inference servers, autoscaling, GPU cost, getting custom models onto customers' cloud/servers/devices. Honest framing: I'm not a model researcher. My depth is serving and production ops; the model side is where I'd learn fastest, and I learn fast.

So I ran your stack instead of talking about it. Everything is reproducible from the repo (RTX 5090 desktop, full logs and scripts included), and everything below is on your current release, 0.3.46: **https://github.com/jhammons/fermion-on-rtx5090**

- Decode 270.3 tok/s single-stream — ~2.6× the 102.1 tok/s your model card claims on a fanless MacBook Air M5, and above your top published CUDA chat number (205 tok/s, H100). On the same GPU, decode went 193.1 → 270.3 tok/s between 0.3.37 and 0.3.46 — +40% in three days.
- The speculative draft head is workload-dependent: on 0.3.46 it adds +22% decode (222.0 → 270.3) but makes prefill ~4× slower (4,725 → 1,184 tok/s); on 0.3.37 it was marginal here. Your M5 numbers (44.4 → 102.1) suggest the payoff is bandwidth-bound on Apple silicon. (Details in the README; happy to be wrong.)
- The new CPU backend runs Neutrino-2 at 12.2 tok/s on my 16-core desktop — below your claimed 17.3 on the M5 Air (higher memory bandwidth), but a real "no GPU required" option.
- Phonon-2.5 on CPU: word-perfect on the JFK clip, steady-state 1.027 s; marginal decode ~508× real-time — consistent with your 6–20 s/hr claim.
- The API surface works as advertised: streaming TTFT 4 ms, tool calling, JSON mode, and `reasoning_effort` genuinely scaling the thinking budget. Quality spot-checks 4/4, including the bat-and-ball trap.
- I reproduced your two open HF discussions and verified both fixes: the stuck detector cuts an identical tool-call loop from 7 turns to 3 (discussion #18), and `FERMION_MODEL_DIR` now honors the download location (discussion #28). Collider's one-shot mode works as documented — auto-spawns the server, answers, cleans up.
- Three DX issues written up in the README: bench/serve spec-default mismatch; `--device` docs say cpu/mps while GPU is auto-used; `bench --warmup` defaults to 1 token.

You asked for the hardest model problem I've solved — honestly, mine have been serving-side: standing up Atlassian's first disaster-recovery systems on EC2, and running a hybrid Elasticsearch data lake across AWS and ESX without downtime. The most interesting model-adjacent question I've engaged with recently is the spec-head observation above — why a head's payoff varies by chip and by runtime release, and what that means for where you put inference.

If you brought me in, the first thing I'd build is a permanent eval/bench harness that runs on every release and holds it to its own numbers — your docs lag the runtime by days, and "the numbers in the model card are already beaten" is a message worth being able to send automatically.

CV attached; GitHub: github.com/jhammons.

— Jason Hammons
jason@hammons.llc

---

## Send checklist (before sending)
- [x] Re-run bench + API tests on 0.3.46 — done; repo README updated (commit pending)
- [x] Test `--backend cpu` (Neutrino-2 CPU) — done; 12.2 tok/s, honest note in README
- [x] Reproduce HF discussions #18 / #28 — done; both fixes verified, written up in README
- [x] Test Collider — done; one-shot works as documented
- [ ] Attach jhammons-resume-2026.pdf (in /home/jch/Personal/Records/Employment/Resume/Current/)
- [ ] Optional pre-send: reply to HF discussions #18/#28 with the verification results (short, friendly confirmation from a stranger's machine — good-faith engagement signal)
- [ ] Send Tue–Thu morning; follow up once after 7–10 days WITH new evidence, not "just checking in"