# Course format

Every Groundwork course follows the same shape.

## Structure

- **Course** → **Parts** → **Chapters**.
- **A few long-term projects, not one per chapter or Part.** Each course has two to four non-trivial projects. Each project runs across several Parts as a sequence of **milestones**, so the same codebase grows as new ideas arrive.
- **Big projects are specifications.** A milestone gives you a written spec (inputs, outputs, rules, edge cases) and checks only that given inputs produce the expected outputs, on hidden tests. How you build it is up to you. Projects use the coding judge (`learnharness/runner.py`, Python or C++) or, in the GPU course, the in-page simulator.
- **Every course closes with one capstone project** near the end, followed only by a short "reality" Part. The capstone reuses the earlier projects' code where it can, and is portfolio-grade: you build it, measure it, and write it up.
- **Chapters gate on exercises and a quiz; projects gate on milestones.** A chapter is complete when its exercises pass and its quiz scores at least 80%. Completing it unlocks the next chapter. A project milestone unlocks the Part that depends on it.
- **Every Part has one real-world scenario** (where it fits the subject): an open-ended engineering brief with realistic context and constraints. Success is a measured outcome reachable by more than one approach ("2× fewer cycles", "fit a 90 µs frame budget"), plus a design write-up (≥150 words) on what was measured, the alternatives weighed, and the trade-offs. The Ask panel can review the write-up like a senior engineer in a design review.
- **Every Part ends with a checkpoint quiz**: cumulative questions across the Part, required before the next Part opens.

## Chapter template

New chapters follow an eight-section textbook template. Each section is a `<section class="blk" data-n="NN">` in the chapter HTML, and the chapter's `blocks` in `course.json` name them for the chain at the top of the page.

| | Section | What it contains |
|---|---|---|
| 01 | **Objectives and prerequisites** | Three to five things you will be able to *do* (build, calculate, diagnose, evaluate), and the concepts you need first, with links. |
| 02 | **Why it matters** | The real problem these ideas solve, and what goes wrong in practice when they're misapplied. |
| 03 | **First principles** | The mechanics, rules and mathematics, with every term defined on first use. Analogies only as a bridge to the rigorous version. |
| 04 | **Execution** | A repeatable procedure, then end-to-end worked examples showing every intermediate step: code, numbers, traces. |
| 05 | **Pitfalls and troubleshooting** | The three to five most common mistakes, how to diagnose and fix each, and the edge cases where the usual rules break. |
| 06 | **Lab** | A mini-project you complete before moving on: constraints, deliverables and a self-grading rubric. Its checkable parts are the chapter's exercises, coding problems or problem set. |
| 07 | **Summary** | A dense one-paragraph cheat sheet and a checklist for practical use. |
| 08 | **Readings** | Required and optional readings. |

The **diagnostic quiz** (section 6 of the textbook template) is the chapter's graded quiz, shown after the text. Its questions mix "why" questions with scenario-based troubleshooting, and each question's explanation is the answer key: why the right answer works and why the tempting wrong ones fail. It's graded on the server, so answers never reach the browser.

Earlier chapters use a five-block walk (the real problem, the smallest idea, add one block, the whole machine, reality) or, in the interview courses, a pattern walk (signal, core idea, invariant and template, thinking trace, traps). They are being upgraded to the template above.

Each chapter includes, where they fit:

- **Diagrams**: static SVG for every key idea.
- **Animations**: step-through visualisations you control (play, step, scrub).
- **Simulations**: interactive models you drive with parameters.
- **Terminal**: an in-page editor and console to run code.
- **Exercises (hard gate)**: the next chapter unlocks only when this chapter's exercises pass.
- **Coding problems**: Python or C++ against hidden tests; a chapter passes at 70% solved.
- **Problem set**: numeric and multiple-choice problems at three levels (★ mechanics, ★★ analysis, ★★★ design), with hints and worked solutions.
- **Quiz (hard gate)**: 5–8 questions (multiple choice, multi-select, numeric), graded on the server, retakeable.
- **Ask panel**: a Q&A agent that knows the current chapter. It answers questions and gives hints, never solutions.
- **Readings**: textbook sections and papers, marked required or optional.

## Exercise types

- **Predict**: answer a numeric or multiple-choice question before the animation reveals the answer.
- **Code**: write code in the terminal or the judge. It's checked against hidden tests.
- **Perf**: code that must also hit a measured target (e.g. memory transactions, simulated cycles, % of roofline).
- **Diagnose**: given a broken or slow artifact, find and fix the cause.
- **Spec**: a project milestone. Implement a written specification; hidden tests check that inputs give the expected outputs.
