# Design log

Decisions and results in order, including what went wrong.

## Entry 1 (2026-11-28): scope, domain and reward

**Question.** Can GRPO on a 1.7–4B open model close the gap to an API model on Hinglish tool calling, measured
with a reward that has been audited before training?

**Domain.** Indian Railways cancellation refunds: the answer is computable by a deterministic rules engine, needs no
identifiers (no PNR, payment or Aadhaar), and Hinglish is how many users write about it. Refund-status lookup is out
of scope (the official assistant does it from railway systems); calculating and explaining refunds is in scope.

**Rules.** The 2026 schedule (72 / 24 / 8 hour windows, 25% and 50% tiers) is from secondary sources that agree on
the windows; the effective date (1 April vs 1 June 2026), the minimum charge on the percentage tiers (class flat
charge vs ₹240) and EC's flat charge disagree. The table keeps the 2015 rules' structure where sources disagree and
is marked `verified=False`. Boundaries: exactly 72 h falls in the 25% window, exactly 24 h and exactly 8 h in the 50%
window. GST is not modelled.

**One meaning for a call.** `tools.canonical_args` is the only definition of what a call means; the executor runs on
canonical arguments and the strict grader compares them, so a call is correct exactly when the tool would behave
the same. "₹4,500", "4.5k", "dedh hazaar" and 4500 are one fare.

**Reward.** Strict, plus three graders that are strict except for one thing (`name_only`, `claim_trust`,
`script_blind`) and one harsh grader (`literal_args`). Each hack policy is the oracle with one deviation, so the
audit matrix shows each blind spot in isolation. The contract (oracle 1.0 everywhere, no-op 0, each hack paid in
full by its own grader and rejected by strict, no second blind spot) is a test.

**Found while building.** The audit's first run had `script_blind` paying the English replier 96.9%, not 100%: the
"asks for the missing detail" check only knew Hindi keywords on Devanagari turns. The language is a separate check,
so the slot check now accepts keywords from every language. A dataset test caught the numeral parser joining
"saadhe teyees hazaar, 3 ghante" into 23,503; punctuation now ends an amount.

## Entry 2 (2026-11-28): the rules baseline exposed the test set

**What happened.** A regex slot-filling baseline (no model), written from the generator's own surface tables, passed
**96.5%** of the test set and 100% of call turns. Splitting by template kept phrasings apart, but every class
spelling, status word and number form was shared across splits, and the baseline read the same tables. A test set
that a regex passes cannot show a gap that only training closes; gate 1 would have measured noise.

**Changes.**
1. Test-only spellings: about 60% of test turns write the class in a spelling that train, dev and the rules baseline
   never see ("teesra AC", "slpr", "थ्री एसी").
2. No ambiguous clarify labels: a confirmed Tatkal ticket refunds nothing whatever its class or fare, and RAC or
   waitlist clerkage does not depend on the class, so those turns no longer expect a question for that detail. A
   clarify turn with several missing details passes when the question asks for any of them.
3. English turns no longer write "8 hazaar 500"; they get "8 thousand 500".
4. A 60-turn hand-written hard set, the same ten tickets in each language: implicit passengers, per-person fares,
   PNR and seat numbers, "ek lakh" in an idiom, typos, fares in words, "a week", and policy questions that never
   say "TDR". It was drafted by the project's coding assistant and is tagged `review:pending` until reviewed.

**After.** The rules baseline passes 65.9% of the test set (95% CI 61.2–70.4%) and 55.0% of the hard set
(42.5–66.9%); 20% of hard-set calls. The reward contract still holds.

**Still true.** The generated turns are templates; the hard set is small (60) and unreviewed. Gate 1 should be read
on the test set *and* the hard set, and the hard set should grow from real (consented, redacted) user turns.

## Entry 3 (2026-11-29): a hardening pass before any model is served

**What happened.** Nine parallel reviews (frontend, API, storage, agent loop, redaction, numerals and language,
reward, eval clients, end to end) and one independent review of their combined change. About 60 bugs were found and
fixed; the tests went from 101 to 640. The generated data, the audit and the rules baseline are byte-identical, so
no published number moved.

**The ones that mattered.**
1. Reward holes strict paid for: a reply listing several guessed amounts passed every answer turn; swapping the
   refund and the deduction passed; one question asking for every detail passed every clarify turn; an hours value
   0.005 over a window boundary passed although it changes the refund. Each is now a check with a test, and the
   reward contract still holds.
2. Parser: a minus sign was dropped, so `total_fare="-4500"` became a valid call; precomposed nukta letters
   (U+0958–095F) gave wrong values with no error ("डेढ़ लाख" read as 1,00,000); a comma that is not a digit
   grouping joined numbers ("4500,3 ghante" read as 45,003).
3. Privacy: phone numbers with spaces or hyphens, split PNRs and UPI IDs were stored unredacted, while the card
   rule destroyed fare lists and dates.
4. Service races: concurrent messages could pass the per-session quota, and concurrent sessions the daily spend
   cap. Both are now reserved in one SQLite transaction, and concurrency tests with barriers check exactly-N.
5. Eval: a crash mid-write made a run unresumable, and a malformed 200 response aborted the run instead of masking
   the example.

**Still true.** `reply_matches` accepts a mostly English reply with two Hinglish marker words for a Hinglish user;
changing it changes the grader, so it waits for the native review of the hard set. A model call already in flight
cannot be cancelled, so a timed-out turn finishes in the background (its spend is still settled).
