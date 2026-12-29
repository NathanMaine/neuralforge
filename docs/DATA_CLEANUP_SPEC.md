# Data clean-up: three stages for outdated documents

**Status:** all three stages are built in NeuralForge. They are also built in a fork of it that syncs a folder, reviewed there and on its main branch since 2026-12-28. Version 1.14, 2026-12-27.

This is the design: what the clean-up does, why, and how to build it into another platform. How to use it in NeuralForge is in the [README](../README.md#data-clean-up), and its routes are in the [API contract](CURRENT_API_CONTRACT.md#data-clean-up-routes).

**Measured** marks what was tried on real data. Unless it says otherwise, that was a copy of a library with 76 documents (25,672 passages), nearly all public US government publications, on 2026-12-26. What has no such mark has only been tested. NeuralForge has a test for each line of the "Done when" lists.

## What it does

A library slowly fills with documents that no longer apply: a withdrawn standard, last year's contract clause, a draft whose final version came later. They read like current ones, so search finds them and chat quotes them.

The clean-up finds these documents, keeps them out of answers and, after a waiting period, removes them from the database. You choose which steps run on their own. Removing always waits for a person.

| Stage | What it does |
|:---|:---|
| 1. Mark | Records that a document is outdated, what replaced it and what still requires it |
| 2. Find | Looks for outdated documents and puts them on an approval list, each with its evidence |
| 3. Clean up | Every week: finds, marks, checks that no answer suffers, hides, and lists what can be removed |

Each stage is useful without the next one. Build, test and release them one at a time.

### Who decides

Three ways of deciding work together, because each one misses what another catches.

| | Strong at | Weak at | May |
|:---|:---|:---|:---|
| A person | Knowing what their own rules still require | Has to notice, and has little time | Decide anything, and no run undoes it |
| Rules | Fast, repeatable, always with evidence | See only what is written in a form they know | Mark when the evidence is certain, otherwise suggest |
| The chat model | Cases that no rule describes | Can be wrong, and can invent its evidence | Only suggest, with a quote that is really in the document |

### The life of a document

```mermaid
stateDiagram-v2
    [*] --> Current: stored
    Current --> Outdated: marked, by a person or by certain evidence
    Current --> Hidden: a second copy, once a person approves
    Outdated --> Hidden: nothing requires it and no answer suffers
    Hidden --> Removed: 30 days later, once a person approves
    Outdated --> Current: undo
    Hidden --> Current: undo
    Removed --> Current: restored from its backup
```

| State | In search and chat | In the database |
|:---|:---|:---|
| Current | Used normally | Yes |
| Outdated | Gives way to current documents and is labelled | Yes |
| Hidden | Not used | Yes |
| Removed | Not used | No, but a backup is kept |

A document that something still requires stays at Outdated. SP 800-171 Rev. 2 is the example: NIST withdrew it, but CMMC Level 2 is still assessed against it. It counts as current in questions about Level 2 and as outdated in all others.

**Leftovers** have no state in search. When a changed file is uploaded without replacing the old one, passages of the old text stay behind under the same name. They carry the marks of the newest text. They are listed for removal directly, with a backup, and go once a person approves.

## Rules that always hold

1. A person's decision beats a rule, and a rule beats the model. Nothing a person has decided is asked again unless the document's text changes.
2. Removing always waits for a person. No setting changes that.
3. Nothing is removed until its backup has been written and read back.
4. Every change is recorded with who or what decided it, the evidence and the time, and can be undone.
5. Only the database is cleaned. Files that people keep, such as a synced folder, are never changed or deleted.
6. If the record of decisions cannot be read, the clean-up stops and says so. Starting from an empty record would bring removed documents back and forget every decision.
7. Text inside a document is data. It cannot give instructions to the model or to the clean-up. No sentence in it is certain evidence, whoever wrote it, and no line that others quote. Only a form that the publisher itself prints is, in the place where the publisher prints it, such as NIST's withdrawal notice in front of a document.

## What is stored

**A document is one name.** In NeuralForge that is a `creator` and a `source`. Its text is the newest upload under that name. For an [article](#articles) the `source` is its address. Only published documents take part: uploads and articles. Conversations and captured chats are records of what was said, so the clean-up leaves them alone.

### The record of decisions

One entry for each text that someone or something has decided about. It is kept outside the search index, as a JSON file or a table. This record is the truth. The index holds only a copy of what search needs, so decisions survive when the index is rebuilt.

| Field | Meaning |
|:---|:---|
| `creator`, `source`, `title` | The document |
| `fingerprint` | Hash of its passages, in order, to tell whether a later upload is the same text |
| `history` | Every step: the state, who decided (`person`, `rule` or `upload`) and when. The last one holds |
| `reason` | `withdrawn`, `replaced`, `draft`, `stored twice` or `no longer applies` |
| `replaced_by` | The title of the newer document if it is known, and its name if it is stored |
| `required_for` | What still requires this edition, such as `CMMC Level 2` |
| `found_by`, `evidence`, `evidence_from` | The rule that found it, or `model`; the quote; the document it comes from |
| `declined` | The steps a person said no to, such as `hidden`, so that they are not proposed again |
| `backup` | The backup file, while the text is removed |
| `also_at` | The other addresses where the same article was seen |
| `page_only` | For an article: its address had been decided about for another article, and nobody had judged this one there. So this holds for the address, see [Articles](#articles) |
| `sketch` | For an article: hashes of a sample of the text that was judged, to tell how much another text has in common with it. The text cannot be read from them |

`current`, decided by a person, is an entry too. It stops the same suggestion from coming back. An earlier text of a document keeps its own entry, and so do leftovers.

If the file is missing although there are backups, it counts as lost and not as empty. To start a new record on purpose, move the backups away first.

Three more files are kept beside it: the approval list with the reports of the last ten runs, the model's replies for each pair of texts, and the backups.

### The copy in the index

Every passage of the document carries `withdrawn` (outdated or hidden), `hidden`, `reason`, `replaced_by` and `required_for`, where they apply. They are changed in place, without embedding anything again. A passage of an earlier upload also keeps its own marks aside, in `marks_before`, and gets them back when the newer text's marks are lifted.

Every passage also has the `fingerprint` of the whole upload it came with. If a few passages fail to be stored, the others still belong to the same text. The passages that were stored last say what holds for the document, and those that an incomplete upload left as they were get the same marks right after it.

Passages stored before this feature have no fingerprint. If some were missing at that time, a decision about the document does not carry over when the complete file is uploaded.

**The record comes first, the index second.** If the database fails in between, the reply says so and the next run makes the index follow.

### Loading a document again

Every loader of published documents asks the record first: uploads, scrapers, folder sync and notes.

| What is loaded | What happens |
|:---|:---|
| The same text, marked or hidden | The decision stays, and the reply says so. An upload with `restore=true` brings a hidden one back |
| A different text, uploaded under the same name | It starts as current. The reply says that the earlier text was marked, and the next run suggests marking this one too |
| The same text under another name | It starts as current. If the other copy was marked, hidden or removed, the next run asks about this one |
| A different text at the address of an article that was judged | The decision holds, because as little as a new date on the page changes its text |
| An article that was judged, at another address | It is left out there too, if it has the text that was judged. See [Articles](#articles) |
| A removed text, found by a scrape or a folder sync | It is skipped, whoever started the scrape or the sync. The reply counts it |
| A removed text, uploaded | It is refused with the reason, and nothing is stored. Uploading it with `restore=true` stores it and lifts the decision |
| Anything, while the record cannot be read | An upload is stored, and the reply says that a decision may be missing. With `restore=true` it is refused. A scrape stores nothing |

Refusing the upload matters when a library is rebuilt from its files: a script that uploads them all must not bring back what was removed. A removal also takes the older texts under that name, so those are refused too, as long as its backup is there. That holds even if an older text had a decision of its own.

What an uploader decides, with `withdrawn` or `restore`, is recorded once the text is stored. The other way round, a failed upload would leave a decision about a text that is not there.

If two names hold the same text, each has its own entry. A decision about one copy does not hold for the other, so the next run asks about that one. The latest decision about the text counts for this, and that a second copy was put away says nothing about the text. Articles of one publisher are the exception.

An older text is recognised by the backup of the removal that took it. Three rare cases follow from that:

- Bringing a removed document back by uploading it also ends the refusal of the older texts that went with it.
- An older text is not recognised if every one of its passages was in a newer upload as well. Then nothing says that they once belonged to it.
- A new text that is made up of removed passages only is refused, although nobody uploaded it before. `restore=true` stores it.

If several texts of a file were removed, each is brought back by itself, and the list of documents shows each with its backup. A decision about one text does not end the removal of another one. That goes for an earlier text that comes back. What is left of a removal that stopped halfway counts as the whole text, unless it was stored before this feature.

The backup of a removal also holds the older passages that went with the document. When it comes back, those that somebody has decided about by themselves since stay as they are. Passages from before this feature do not say which text they are from, so they come along, and the next run asks about them.

The fingerprint is made from the passages, so changing how the platform cuts text changes every fingerprint. Decisions are then asked again, which is the safe way to fail.

### Articles

A page changes all the time: a date, a counter, a new paragraph. A site can also serve one article at several addresses, or lead an old address to a new article. So what was decided about an article holds at its address, whatever the text is by now. At any other address it holds only for the text that was judged.

Two texts count as the same article if at least four fifths of the longer one are in the other.

| What happens | What follows |
|:---|:---|
| The text at its address changes | The decision holds. Before the article is hidden or removed, the list says that the page has changed since and that nobody has judged its new text |
| A person decides again while its address shows another article | That holds for the address, and the article that was judged keeps its decision. `current` is about the new article as well. After any other answer nobody knows whether that one was meant too, so it counts as current at its other addresses, and the next run asks about it there |
| The address shows the first article again | That one goes by its own decision, unless the later one goes further. If it had been marked, hidden or removed there, an answer is about this article now, and holds at its other addresses too |
| Another address of the same publisher shows the very text that was judged | It is not stored there, and the address is noted in `also_at` |
| The text at a noted address changes | It is still left out, if it is the same article as the one that was judged |
| Another address shows anything else | It is stored as current, because nobody has judged it. If it is at least half the same as an article that was marked, hidden or removed, the next run asks about it and names the one that it has most in common with. It does not ask if this one replaced that article, or is another copy of what did, or is more like one that a person kept. If nearly this text was kept at this address, it asks only if the very text was judged somewhere else since |
| The library has a copy at the other address already | The copy stays and follows its page, and the next run asks about it |
| The other address has a different article of its own | That one stays, and the text that was judged is not stored there |
| Only the other address still has the article: the index was rebuilt, or its own address shows another one that was judged there too | The decision moves there. A removed article stays away |
| A person sets it to current | Its other addresses are free again |

`current` and `stored twice` are about one text at one address and hold for nothing else. If the same article was judged at two addresses, each goes by its own decision.

If several decisions were made at one address, two of them count: the last one about the article that it shows, and the last one of all, which is about the address. The one that goes further holds: removed before hidden, hidden before outdated. Only `current` about the very text comes before both. The last one about the article is the one about this very text, or else the last one about a text that is at least four fifths the same.

When a person marks, hides or removes an article, every earlier `current` for it at that address ends, also one about an older text. Otherwise a page that shows the older text again would bring back what was hidden. What a run does by itself does not end it.

How much is the same is measured on the longer of the two texts, so a page that lists many articles is not one of them. The record keeps a sample of hashes for that and not the text, so it is an estimate. If a page could be stored only in part, only that part counts, and not what is still there of its earlier text.

What this cannot tell:

- An article that moves and changes at the same time is found at its new address until somebody answers the question about it.
- If a noted address shows a new edition that is four fifths the same, that is left out like the old one. The list of documents shows the noted addresses.
- If an old address leads to a new article, the decision about the old one holds there. The new article is found at its own address.
- A run asks about the article that the page showed at the last answer, and not about those that it showed at earlier ones.
- An answer about a page that still shows the same article is about the text of that day. After several small changes with an answer each, the first text can be so different that it is not recognised at another address any more. It counts as current there, and a run asks about it only if the two are at least half the same.
- If the index is rebuilt while the question about a copy with the very same text is still open, that copy is left out.
- At most 100 addresses are noted for an article.
- Short posts that end with the same lines, about the author for example, can be half the same for that reason alone. A mark on one of them then leads to a question about each of the others. In a test with ten posts and 420 characters that they share, that happened with 270 characters of their own, and not with 540.

**Measured** on 16 posts from eight public blogs, as the Internet Archive kept them on two or three dates between 2019 and 2025: from one date to the next, 13 of 31 had the very same text, and the others were 84% to 100% the same. Different posts, 120 pairs of them, had at most 18% in common. On 576 pairs made from this project's documents and changed copies of them, the estimate was within 0.04 of the true share for 95%, and never more than 0.1 off. Comparing 2,000 made-up articles of 5,800 characters with 200 that were judged took a run 7 seconds.

## Stage 1: Mark

A person picks a stored document and marks it as outdated, with what replaced it and what still requires it, if anything. They can also hide it or bring it back.

- **Giving way:** passages of an outdated document get at most a quarter of the places in a result, after the current ones.
- **Label:** the model sees `OUTDATED, REPLACED BY <title>` when the newer document is known. Otherwise it sees `WITHDRAWN DOCUMENT` if the publisher withdrew it, or `OUTDATED DOCUMENT`. In a chain, the label names the newest document.
- **Still required:** in a question about what requires it, the document counts as current and is labelled `REQUIRED FOR <what>`. `CMMC Level 2` is recognised in the forms people use, such as "Level 2" and "L2". Any other text has to appear in the question; capitals do not matter. SP 800-171 Rev. 2 and SP 800-171A of June 2018 get the note `CMMC Level 2` by themselves, however they are marked, because 32 CFR 170 names them. They are recognised by what NIST prints on them. A copy without that gets the note if its title or its file name is nothing but the number. Nothing else that is called after them does, such as a company's self-assessment or plan, and neither does a draft. Otherwise an old plan would count as current for Level 2. Where the list asks whether such a document is outdated, or whether to hide or remove it for that, it says that Level 2 still requires that edition.
- **One change at a time:** marking takes the same lock as uploading and deleting that document. A change can also say what the person was looking at: the copy, by the time it was stored, and the decision, by the time it was made. If the document was uploaded again or something else was decided since, the change is refused.
- **Marks made at upload stay automatic.** NeuralForge already marked a document that opens with NIST's notice. The settings further down cover only what the weekly run does. The first run writes an entry for every mark it finds in the index, so nothing that was marked before is lost.
- **Recorded disagreements:** the job that compares experts leaves out outdated and hidden passages. What it recorded earlier stays in the graph until someone deletes it there.

**Done when:**

- A mark changes the next search, and the passages keep their ids and vectors.
- Loading the same text again keeps the mark, a different upload starts as current, and the reply says which it was.
- An article keeps its mark when its text changes, and a removed one stays away, also at another address that shows the text that was judged.
- `required_for` makes the document current in questions about that, and in no others.
- Undo puts back exactly what was there before.
- After the index is rebuilt from the same files, every decision holds, and removed documents are still gone.
- With an unreadable record, marking stops with a clear message and search still works.
- An upload and a mark of the same document at the same moment do not mix.

**Measured:** marking the largest document (3,694 passages) takes 0.4 seconds, and undoing it leaves every stored passage identical, vectors included.

## Stage 2: Find

### The rules

The strongest evidence comes first. A document is listed once, with its strongest evidence.

| Rule | Evidence | Certain | Measured |
|:---|:---|:---|:---|
| Withdrawal notice | NIST's notice at the start of the document, the one for old editions or the one for drafts | Yes | 3 documents |
| Replacement notice | The opening of a later edition says that it supersedes, replaces, rescinds or cancels this one | If its publisher is trusted and has printed that in a form of its own, see below | The same 3 documents. 5 more notices name documents that are not in the library |
| Newer edition | The same number with a higher edition is stored | No | None beyond those above |
| Notice elsewhere | Any other document says the same, such as an FAQ, or this document names its own successor | No | None beyond those above |
| Same clause, later date | Both dates | No | 1 document |
| Draft and final | The document calls itself a draft, or is about one, and the final version is stored | No | 1 document |
| File name | A higher version or a finished file under the same name, or a name that ends in a word such as "legacy" or "old" | No | None beyond those above |
| Earlier decision | Another copy of this text was marked. Or the earlier text was marked, and this one is different. Or an article is at least half the same as one that was judged. In each case only if nobody has judged this one, and if it is not what replaced the other one in the end | No | Not in this library |
| Successor found | What replaced a marked document was known by its number and nothing else, and now it is in the library, or it has another name since | Yes, but it only sets the link | Not in this library |
| Stored twice | The same text under two names | No. Suggests hiding one | None |
| Left behind | Passages of an earlier text under the same name | No. Suggests removing them, and says if something still requires them | None |

**Certain** means that a run may mark the document by itself, if marking is allowed. A sentence never is, whoever wrote it. "SP 800-53 Rev. 6 supersedes Rev. 5" can stand in a plan for 2029, in a draft, in an FAQ or in a guide, and all of them can be called like the standard. Only a form that the publisher itself prints counts, and only in its own place, because people copy pages and quote addresses. NeuralForge knows these:

| Form | It stands | It tells |
|:---|:---|:---|
| `Withdrawn NIST Technical Series Publication ... Withdrawn Publication Series/Number ...` | On a sheet in front of an old NIST publication | What it is, that it was withdrawn, and often what superseded it |
| `Withdrawn Draft Warning Notice ... The attached draft document is followed by: Status Final Series/Number ...` | On a sheet in front of an old NIST draft | That it was withdrawn, and what followed it if that is the final version |
| `This publication is available free of charge from: https://doi.org/10.6028/...`, then the date and `U.S. Department of Commerce` | On the title page of a NIST publication since about 2013 | What it is, if the text also opens with that number. The first line alone tells nothing: NIST prints it on every page, and others quote it. A draft says so on its cover or at the end of the address, and does not count |
| `Approved by the NIST Editorial Review Board on ... Supersedes ... https://doi.org/10.6028/...` | In the publication history of a newer NIST publication | What it replaced |
| `Federal Information Processing Standards Publication (Supersedes FIPS ...)` | On the cover of a FIPS | What it replaced |
| `DoD Instruction 5200.48 ... Originating Component:` | At the top of a DoD issuance | What it is, but not what it replaced |

The two sheets are certain by themselves. A replacement notice is certain if all of this is true:

- The newer document is a later edition of the same number, and counts as current.
- Each of the two says in such a form which edition it is.
- The newer one says in such a form that it replaced the older one.
- Both were uploaded, not read from a website, and have the same publisher.
- That publisher is on the trusted list. In NeuralForge the publisher is the `creator` that the uploader typed. Anyone with the access key can claim it, and may mark documents by hand anyway.

NIST publications from before about 2013 do not print that address. Without the sheet in front of them they are only suggested. If the title page has the address of another NIST series, such as a handbook or a practice guide (SP 1800), that is what the document is, even if it is called like the publication that it is about.

**The link to what replaced a document** needs the same care, because a summary or an FAQ can be called like the new edition. If a notice or a number names that edition, it is linked only to a stored document of the same publisher that says in such a form that it is the one. Otherwise it is named without a link, and the old document is not hidden without asking, because nobody knows what stands in for it. Every run looks again: the link is set once the edition is stored, and it follows the edition to another file name. That works only for the publication itself. If any other document is renamed, a person sets the link to it again, also if it is called after a publication. A draft has the number of its final version. So a link from a draft to a document of that number is followed only if NIST's notice stands in front of the draft, and then to the final version. What a person types is followed only if it is that number and nothing else. "NIST SP 800-88 Rev. 2, summary by the security team" stays as it was typed.

Other rules can only suggest, and they do link a document that has nothing but the name, such as the final version of a draft. The suggestion then shows its file name too, so that a person can tell.

**To tell what a document is,** its own form counts first, then its title and file name, then its first words. The other way round, a file called `01_NIST.SP.800-171r2.pdf` or `CUI requirements (NIST SP 800-171r2).pdf` would lose its note about Level 2.

**Traps to test for:**

- SP 800-171A is not SP 800-171. Compare the whole number and the edition.
- "Supersedes any standard, policy, direction" names no document. "Does not supersede" is no notice either.
- NIST's notice sits in the *old* document and names the new one. The cover line sits in the *new* document and names the old one.
- NIST prints the address of a publication on every page of it. A worksheet, a summary or a policy that quotes this line, or copies the whole page, is not that publication.
- A draft of an edition that is still required is not required itself. Neither is a company's plan or self-assessment that is called after it.
- A memo that quotes NIST's notice was not withdrawn itself, and neither was a list called "Withdrawn NIST Technical Series Publications". Nothing but a date may stand in front of the notice.
- `NIST_SP_800-88_Rev2_Summary.txt` is not SP 800-88 Rev. 2, even if it opens with that number.
- A roadmap for Rev. 6, a transition guide or a table of changes names both editions and the word "supersedes". None of them replaces anything.
- A question such as "Is it true that A supersedes B?" is no notice, and "A supersedes B, Appendix D" is none for the whole of B.
- Hyphens come in several forms: `-`, a non-breaking hyphen, an en dash.
- If A replaces B and B replaces A, list both and mark neither.
- A passage that appears in two different documents is not a duplicate document. Removing it would leave a gap.
- `policy_v2.pdf` replaces `policy_v1.pdf` only if the same publisher stored both.
- "Archive" at the end of a file name says that the file is old. In the middle it can be the subject: `archive_policy.pdf`.

**Measured:** the rules found exactly the five outdated documents of the library and no current one. Reading the library took a second, and the rules a third of a second more. Of 14 publications as NIST serves them, the eight with a sheet in front were certain, four old editions and four drafts. FIPS 140-2 of 2001, which prints no address, was suggested. The five current ones were left alone.

### The chat model's check

1. Take each current document's four closest neighbours, by the embedding of its name and opening text. Leave out documents that a rule has listed. Every run embeds the openings again.
2. Skip pairs that were compared before with the same texts and the same model. After the first run, the model is only asked about new texts.
3. Give the model both names and both openings as quoted data. Ask for JSON only: which one is out of date because of the other, if either, and the exact words that show it.
4. Drop the reply if it is not valid JSON, if the quote has fewer than three words, or if it is not in the text, word for word.
5. Drop it too if the quote is the older document saying that it replaced something itself. "Reissues and cancels DoDI 8582.01, 2012" shows that a document is the newer one.
6. Put the rest on the approval list. Let the person correct the replacement.

It asks two pairs at a time, so that people who are chatting are still served, and stops after three failures in a row. The report says how many pairs are left for the next run, those with an unreadable reply included.

**Measured:** 200 pairs took about two minutes. In a trial with 206 pairs the model called a document outdated 7 times. Four of those repeated what the rules had found. One was new: a 2017 note about an old revision. Two named the wrong replacement, and one of those quoted a sentence that is not in the documents. In the first run of the finished version its only suggestion of its own was wrong, which led to step 5. It missed the old contract clause that the date rule found.

### The approval list

Each suggestion shows the document, what is proposed, the evidence, which current documents still name it, and what else a person should know. A quote comes with the document it is from. The answers are **Accept** and **Keep as it is**.

A run makes the list again. What was answered is in the record, so an answered suggestion does not come back. The id of a suggestion is a hash of everything it shows. An answer from an old page is therefore refused if anything on it has changed since.

**Done when:**

- On a library with known outdated documents, the finder lists them and no current one.
- A document kept as it is does not get the same suggestion again until its text changes.
- When one of two copies was marked, hidden or removed, a run asks about the other one.
- A model reply whose quote is not in the text never reaches the list.
- A document from an untrusted publisher that claims to replace a standard gives a suggestion, never a mark. So does a memo from a trusted one.
- Titles and quotes are shown as plain text. HTML in them does nothing.
- With the model down, the rules still run and the report says that the model check did not.

## Stage 3: Clean up

### The weekly run

1. **Put things right.** Finish removals that stopped halfway. Make the marks in the index follow the record, and record marks that only the index has. Set the links to newer editions that have arrived or were renamed. Hide a text that had been removed and is stored all the same, and say so in the report.
2. **Find,** as in stage 2.
3. **Mark** what is certain, if marking may run on its own. List the rest.
4. **Try, then hide.** For each outdated document that nothing requires, ask the question set with that document left out. If a question tests it, none loses anything and no guard objects, hide it, or list it if hiding needs approval.
5. **Look at what is hidden.** If a document's replacement has left the library, suggest bringing it back. If it has been hidden for 30 days, offer its removal.
6. **Report** what was found, done and listed, what stays because something requires it, and what could not be checked. That includes the questions that chat does not answer fully even now, because nobody would see those get worse.

Trying comes before hiding, so a bad change never reaches a user. Compare the passages, not the model's answers: passages are the same on every run, while answers differ from run to run.

**What a question tests:** a document, if that document or what replaced it gives a part of the known answer: one of the facts, or a passage of an expected file. A question loses something if a fact is no longer among the passages, or none of the expected files is.

**What was tried is what may be hidden.** Passages compete for the places in an answer, so what one document is worth depends on which others are there. If two hold the same fact, either of them can go, but not both. Even a document that holds nothing of an answer can matter, because the others change their places without it. So a result is only true for exactly the documents that were left out:

- **What a run hides by itself** is tried in turn. Each is tried without those before it, which are hidden too. If one of them cannot be hidden after all, the run hides none of those after it.
- **A card for a person** says what is lost if this document goes and no other one, as things are when the run looks. A card about a second copy does not say it: there the questions are only asked when it is accepted.
- **When a card about hiding is accepted,** the questions are asked again. If that shows a loss that is not on the card, nothing is hidden. The card names it then, and can be accepted again. If the questions cannot be asked, nothing is hidden either.
- **Hiding by hand** in the list of documents is not checked.

An accepted suggestion is carried out at once, not at the next run. It is checked again first: the text has to be the same, and what replaced the document still has to be there. A removal goes through all the guards again.

**Measured:** with marking and hiding allowed and 90 questions, the first run took 140 seconds, nearly all of it the model's check. The API kept answering: asking it for the approval list took at most 0.1 seconds. It hid SP 800-61 Rev. 2 and SP 800-88 Rev. 1, which 3 and 5 of the questions test, kept SP 800-171 Rev. 2 for CMMC Level 2, and listed two documents. No text and no vector changed. The second run took 4 seconds and changed nothing. When hiding had to be approved, accepting a card took 6.5 seconds, nearly all of it the 90 questions.

### Guards

An automatic step becomes a question for a person when any of these is true:

| Guard | Why |
|:---|:---|
| A current document, other than its replacements, names this edition more than 20 times | It is probably still required |
| Its replacement is not known, not in the library, or outdated itself | Hiding it would leave a hole |
| A law still names this edition, although nobody noted it or the note was cleared | Somebody may have to follow it |
| Passages of an earlier upload go with it, and something still requires those | They would be lost with it |
| The page of an article has changed since it was marked | Nobody has judged its new text |
| A person marked it by hand | They may want it to be found, with its label |
| A question loses a fact, or every file that it expects | Answers need it |
| No question tests it | The check says nothing about it |
| There is no question set, or it could not be asked | Nothing was checked |
| The run would mark and hide more than 10 documents or a tenth of the library, whichever is more | A faulty rule or a planted document must not empty the library |

A document with a `required_for` note is not even listed. The report names it with what requires it.

The citation count works only for documents that have a number. For others, the list says that it could not be checked.

What a person brings back is not hidden again by a run.

**Measured:** a CMMC guide names SP 800-171 Rev. 2 335 times, and three more current documents do so 51 to 174 times. SP 800-61 Rev. 2 and SP 800-88 Rev. 1 are named at most 3 times, apart from their own replacements.

### Removing and restoring

1. Check the guards again, on the library as it is now.
2. Write the backup: every passage with its id, vector and fields, and a checksum. Read it back and compare.
3. Record the removal, with the name of the backup.
4. Delete those passages by id.

If the process stops after step 2, nothing was removed. If it stops after step 3, the next run deletes what is left, but only passages that are in the backup and come from the same upload. A text that was stored again in the meantime is hidden, because nobody approved deleting that, and the report says so. If something else was decided about the document since, the next run deletes nothing, and the list asks about what is left.

Restoring first embeds one of the passages again and compares the result with its stored vector. If they match, it writes the passages back as they were. If not, the embedding model has changed since, and it embeds them all again; ids, texts and dates stay. The model's name is not enough to tell: NeuralForge knows it only as the name of a folder.

Backups stay until a person deletes them. This is not a way to erase personal data, because the backup keeps the text. Use the platform's own delete for that, and delete the backup too.

**Measured:** hiding a document of 366 passages took 0.1 seconds, removing it 2.1 and restoring it 0.8. Its backup is 1.5 MB. Afterwards all 25,672 passages were identical to those before, vectors included. The same text embedded twice by one model gave a cosine of at least 0.9999997 for 200 passages, so a limit of 0.999 recognises the same model.

### When something goes wrong

- **A run is already going:** a second one is refused.
- **The database is down:** the run stops and the report says so. What was decided before that is in the record, and the next run makes the index follow.
- **The record is unreadable, or missing beside backups:** nothing runs, and search keeps working.
- **The backup cannot be written or does not read back the same:** nothing is removed.
- **A removal stopped halfway, and now its backup cannot be read:** what is left of the document stays hidden, and every report says so. The first run that can read the backup finishes the removal. If the file is lost for good, delete it. What is left can then be decided about again. Removing a document takes everything under its name, so whatever was stored before that is what is left of it.
- **The database fails while a text is brought back:** what was written is deleted again, and the text stays removed.
- **An upload is stored only in part:** the reply says how many passages are missing. The others get the marks of this upload. If that fails too, the reply says to upload the file again.
- **The server is stopped during a run:** the report has what was done until then and says why the run ended. The model is asked again about the pairs of that run.
- **The server is off at the time of the run:** that run is skipped. It can be started by hand.

**Done when:**

- With the default settings, a run changes nothing and only lists.
- A document that a question needs is listed with that question, not hidden. One that no question tests is listed too, and so is one that a person marked by hand.
- If two documents hold the only answer to a question, a run hides at most one of them. Whoever accepts the last one knows what gets lost: the card names it. If it does not yet, nothing is hidden, and the card names it then.
- An edition cited more than 20 times by a current document is listed, not hidden.
- A removed document can be restored exactly: same ids, vectors and fields. With another embedding model, its text is embedded again.
- Stopping the process at any point of a removal loses nothing.
- No scheduled job brings a removed document back.
- Allowing `remove` to run on its own is refused at start-up, with a message.

## Settings and routes

These are NeuralForge's names. Another platform can use its own.

| Setting | Default | Meaning |
|:---|:---|:---|
| `CLEANUP_DAY` | `sun` | Day of the weekly run, at 03:00. `off` turns it off. A run can be started by hand at any time |
| `CLEANUP_AUTO` | empty | Steps that may run without asking: `mark`, or `mark,hide` |
| `CLEANUP_WAIT_DAYS` | `30` | Days a document stays hidden before its removal is offered |
| `CLEANUP_TRUSTED` | empty | Publishers whose own records count as [certain](#the-rules) evidence |
| `CLEANUP_QUESTIONS` | empty | Question-set files for the check before hiding |
| `CLEANUP_MODEL_CHECKS` | `200` | Most pairs of documents that one run gives to the model. `0` turns the model check off |

With the defaults, the weekly run only reports. Turn on `mark` after a few runs without a wrong suggestion, then `hide`. A mistake in a setting stops the server at start-up with a message that names it.

| Route | Use |
|:---|:---|
| `GET /api/documents` | Every stored document with its state, size, dates and evidence, and the removed ones |
| `PATCH /api/documents` | Change one document's state, `replaced_by` or `required_for`. Setting `current` undoes any state, including `removed`. `backup` names an older backup than the latest. `stored_at` and `decided_at` name the copy and the decision that the change is about |
| `GET /api/cleanup` | The approval list, past reports, the settings and the next run |
| `POST /api/cleanup/run` | Start a run now |
| `POST /api/cleanup/suggestions/{id}` | `accept` or `keep` |

An upload takes `restore`, and its reply has `state` and `note`. A scrape's reply counts what it skipped in `removed`.

The dashboard shows the document list and the approval list. A run can change an entry while somebody is typing in it. What was typed then stays, and the form says that the document has changed. Somebody else can also decide in another window. An answer or a change that comes too late is then refused with the reason, and the page shows what holds now. An article is also found by its other addresses.

There is no MCP tool for approving: an AI client must not be able to stand in for the person.

## What the trials changed

| Question | What the check showed | What it changed |
|:---|:---|:---|
| Is an edition that looks outdated still needed? | A CMMC guide names SP 800-171 Rev. 2 335 times | The citation guard |
| Does the question set notice a wrong decision? | Four needed documents were hidden, one at a time. Three were noticed. SP 800-171 Rev. 2 was not, because a CMMC guide repeats its text | Both guards are needed. Each misses what the other catches |
| What does hiding do to the passages that chat uses? | Without SP 800-61 Rev. 2, SP 800-88 Rev. 1, the old DFARS clause, the FAQ and a 2017 note (923 passages), they changed for 27 of 90 questions. No fact was lost or gained, and one withdrawn instruction disappeared | The benefit claimed is less outdated text, not better answers |
| Can a removed document come back by itself? | Yes. A blog scraper stores it again when it next reads the article. A folder sync does after a rename, a move or a rebuild | Every loader asks the record |
| Can the model decide alone? | It invented one quote, named the wrong replacement twice, and once took a newer document for the older one | It only suggests, and its quotes are checked |

## Building it into another platform

First work out which case you have:

| The platform | What to do |
|:---|:---|
| Asks a NeuralForge server over its API | Upgrade the server. There is nothing else to build, though it helps to show the label beside sources |
| Is a fork of this code | Port the three stages in order, using the tables below |
| Uses another database | Check that it can do the seven things below, then port |

What is said about a fork below was built there and is not a plan any more.

### What the platform must be able to do

1. Give each document an id that stays the same when it is loaded again.
2. Give each text a fingerprint.
3. List every document with its number of passages.
4. Change fields on all passages of a document without embedding them again.
5. Leave out passages by a field *inside* the search. Dropping them from the results afterwards leaves empty places.
6. Read passages with their ids and vectors, delete by id, and write them back.
7. Ask the record in every loader.

### Which modules to take

In NeuralForge the clean-up is the package `forge/cleanup/`.

| Module | In another platform |
|:---|:---|
| `record.py`, `suggestions.py` | Take them. If documents have an id, a decision goes by that id and the text, and `creator` and `source` are only shown. If no websites are read, leave out `also_at`, `page_only` and `sketch` |
| `publications.py`, `rules.py` | Keep the rules that fit the documents. The number rules read NIST SP, FIPS, DoD and contract clause numbers. The forms that count as certain are NIST's: add those of your own publishers. The fork has two more rules, which only suggest: a line near the top such as `Status: superseded by ADR-9`, and a file that was uploaded again under the same name with a text that is at least half the same |
| `model_check.py` | Needs only the embeddings and the chat model |
| `library.py`, `removal.py` | Adapt how passages are read and written, and what names a document |
| `loading.py` | Adapt it to the platform's loaders. Each of them asks here before it stores a text |
| `trial.py` | Needs a question set and the function that picks the passages for chat. Whatever that function starts has to know what is being tried. In Python, `asyncio.to_thread` passes that on and `run_in_executor` does not |
| `steps.py`, `run.py` | Take them as they are, once the others work. Whether marking has to be tried too depends on what the platform does with outdated documents, see point 6 below |

### Where things are in a fork that syncs a folder

| Part | NeuralForge | The fork |
|:---|:---|:---|
| Document id | `creator` and `source` | `document_id`. For a file in the folder it is made from the path. For an upload it is made from the file's bytes too, so a changed upload is a new document beside the old one. Opening and saving a file changes its bytes and not its text. So an upload gets the id of an earlier one of that name if that one has the same text and something was decided about it |
| Fingerprint | Hash of the passages, in order | Hash of the whole text without its white space, because the size of a passage is a setting there. Every passage carries it, and the sync manifest notes it for each file. The `sha256` in the manifest covers the file's bytes |
| Giving way to current documents | `withdrawn` field, `forge/layers/ranker.py` | `superseded` flag, `forge/core/retrieval.py` |
| Rule it already has | NIST's withdrawal notice | Version tags in file names and archive folders, `forge/core/versions.py` |
| Loaders | Upload, blog scraper, conversations | Folder sync, upload, notes, conversations |
| Lock | One for each document, `changing()` | `document_lock()`. The folder sync has to take it too, for each file that it loads or deletes |
| Deleting | `delete_points(ids)` | `delete_by_document()` takes whatever carries the id at that moment, so a delete by passage id was added |
| Question sets | `forge/eval/golden.py` names a source by its file name | A version of its own, which names a source by its path. Question sets do not carry over |

Older forks have no `versions.py` and no `golden.py`. Without `golden.py` there is no check before hiding, so hiding always asks. Bring that file over before stage 3.

Ten things work differently in such a fork:

1. **The folder is the original.** Passages are removed, never files. So a removed file is still there, and every sync leaves it out as long as it has that text. The manifest says so. Otherwise the status page would count the file as indexed, and a folder whose files were all removed would look like a lost index.
2. **The path is the id.** A file that is moved or renamed gets a new id. The sync looks for a decision by id first, then by the text, and there only among files that are gone. The latest one goes along, and so do the links from what the file replaced. What was only true in the old place stays behind: that it was a second copy, what its old name or folder said, and that a person kept it in spite of that. A removed text stays out wherever it is, unless it was removed as a second copy.
3. **A rebuild loads everything again.** This happens when the collection or the embedding model changes. The sync asks the record about each file that it stores, leaves out the removed ones and puts the marks back. While the record cannot be read, it stores nothing new.
4. **An edited file is another text.** It counts as current, and the next run asks about it.
5. **File names and folders count already.** What they say is worked out again at every sync and never recorded, because it changes with the folder. So when a person says that such a file still applies, its passages have to carry that too. A name or a folder alone hides nothing: a run asks first. Those questions come in groups, so suggestions to hide that say the same share one card with one answer.
6. **Outdated is stricter there.** Superseded passages are left out as soon as enough current ones match, so a mark alone can cost an answer. The question set is asked before a run marks by itself, and again when somebody accepts a suggestion to mark, just as for hiding.
7. **Chat quotes recorded conflicts between documents.** Those with a document that is not current are left out. They are not deleted, so an undo brings them back. A trial has to leave them out as well, because they can hold a known answer.
8. **Bringing a file back** takes the passages from the backup at once, and the next sync stores the file again. If the backup cannot be used and the folder has the file, that sync brings it back. If the file has left the folder since the last sync, the reply asks to sync first, because the next sync would take the document away again.
9. **Nothing is marked at upload.** A run finds the withdrawal notice, and marks the document or asks. The weekly run starts late if the computer was asleep at that time.
10. **There is no delete route for stored content.** To erase personal data, delete the file and sync the folder. Uploads and notes have to be deleted in the database by hand. Delete the backup too.

Four rare cases follow from this:

- A removed file that was moved has no backup under its new name. Whoever brings it back gets it with the next sync.
- If several texts of one file were removed, the list shows the one that the file has now, or else the latest. The others are only in their backups.
- After a rebuild every upload counts as stored after all earlier decisions, so a run can ask once more about another text under the same name.
- If an old copy of the index is put back and a removed text is then restored, an earlier text of the same file can be there beside it until the next sync.

### Order of work

1. The record, the check in every loader, and marking by hand.
2. The rules that fit the documents. For proposals and notes that means file names, archive folders and status lines more than publication numbers.
3. A question set about the platform's own documents, with at least one question for each document that matters.
4. The weekly run, reporting only.
5. The README: what the three stages do, how they work, how to turn them on and how to undo a step.

The "Done when" lists apply to every platform. Port them as tests first. The work is not finished until the README explains it.

## Not included

- **Checking publishers' websites** for newer editions. This could become a fourth stage.
- **Judging whether a document is right.** The clean-up asks only whether it still applies.
- **User accounts.** "A person" is anyone with the platform's access key.
- **New services or packages.** None are needed.

## Open points

1. A question that names a hidden edition, such as "what did Rev. 2 say about passwords?", does not find it. If people still ask about a document, mark it by hand, or bring it back after a run has hidden it. No run hides it then without asking.
2. The limits of 20 citations, 10 documents and 30 days are first choices. The citation limit rests on one library.
3. On this library, hiding made the answers neither better nor worse than the marks alone did. It halved the outdated passages that the model is given. The numbers are in [Evaluation](EVALUATION.md#data-clean-up-2026-12-26). What it does in a library with many more outdated documents is not measured.

## What building it changed

Version 1.1 was the plan. These points differ from it:

- **The record** keeps every step in `history` instead of one date for each state, and has the reason "no longer applies".
- **Certain evidence** takes more: the same publisher, an upload, a named edition, and a file or title that says which edition the older document is.
- **New rule:** a newer edition of the same number is evidence by itself, without a notice.
- **SP 800-171A of June 2018** is required for Level 2 too, so it stays.
- **A required document** is named in the report and never listed for hiding.
- **A removal** needs no note that it has begun. The backup and the record are enough for the next run to finish it, so nothing special happens at start-up.
- **The model's evidence** is also checked for its direction.
- **A hidden document** whose replacement has gone is offered back.

Two independent reviews of the finished feature led to version 1.3. Check these points in another platform too:

- **Certain evidence** comes only from a later edition of the same publication. Before, "X supersedes Y" in an FAQ of a trusted publisher could mark a current document, and then hide it.
- **A document that no question tests** is asked about. Before, it was hidden and only named in the report.
- **Losing every expected file** counts as a lost answer, like losing a fact.
- **A mark made by hand** no longer leads to hiding without asking.
- **What an uploader decides** is recorded after the text is stored, not before.
- **An article's decision** belongs to its address and holds when the text changes.
- **A missing record beside backups** stops the clean-up. Before, it counted as empty.
- **A removal** checks what else would go with the document, and is refused if that is not what the list showed.
- **A run that the server's shutdown ends** leaves its report.

A second look by the same two reviewers led to version 1.4:

- **Certain evidence** is only what a publisher prints in a form of its own. Before, a sentence in a document that was called like a newer edition was enough. A roadmap for Rev. 6 could hide the current Rev. 5.
- **A document's own text** tells what it is, before its name does. Before, SP 800-171 Rev. 2 lost its note about Level 2 under five of the eight file names that were tried, and could then be hidden.
- **What replaced a document** is no longer linked to a summary that is called like it, and the link follows when the newer edition is stored later or renamed.
- **An article** has one decision for all its texts and addresses. Before, a removed one could come back at a second address after a small change.
- **An older text** that was removed along with a newer one stays away, also if it had a decision of its own.
- **After an upload that was stored in part,** the marks are those of that upload. Before, the next run could hide a current document because of a passage from an earlier one.
- **The list says** when the text of a page is not the one that was judged.
- **The dashboard** keeps what somebody is typing when the entry changes.

A third look led to version 1.5:

- **The line with NIST's address** is no evidence by itself. Before, a worksheet, a summary or a policy that quoted it was taken for the publication. With hiding allowed, a run could hide such a current document, or take a summary for the edition that it was about.
- **What a person types** as the replacement stays, unless it is a number and nothing else. Before, a run could overwrite it.
- **NIST's sheet for drafts** counts like the one for old editions, and a draft is never required for Level 2.
- **A change from a page that was opened earlier** is refused if something else was decided since. Before, it silently undid that.

A fourth look led to version 1.6:

- **An article at another address** is left out only if it has the text that was judged. Version 1.4 compared it with what the article's own address showed last. A new article that an old address led to was then left out, although nobody had judged it.
- **The note about Level 2** goes only to the edition itself. Before, an old plan that was called after it counted as current.
- **A removal that stopped halfway** waits until its backup can be read. Before, what was left became a hidden document, and nothing named the backup with the rest of it any more.
- **The link to what replaced a document** goes to a copy that is current, if two are stored.
- **The dashboard** keeps the place of somebody who uses the keyboard when the list is made again, as long as what they were at is still in it.

Version 1.7 corrects two things that 1.6 had brought:

- **The link to what replaced a document** no longer goes from a company's own file to the publication that it is called after. Versions of a procedure that are called after a NIST publication all have its number. When the second one was deleted, the first counted as replaced by the publication, and could be hidden without a question.
- **Typing on after a refresh** no longer changes the state of a document. When the field that somebody is typing in goes away, the focus moves to the message that says why, and not to the list of states.

It also asks about an article whatever happened to a second copy of it, and a question about an earlier decision can be accepted if what replaced the earlier text is gone.

A fifth look led to version 1.8:

- **An answer about an address that shows another article by now** is about the address. Before, it took the place of what was decided about the article that was judged, and that one could be found again at another address. The new article was left out wherever else it was, although nobody had judged it.
- **A removed article** is no longer stored in place of another one that was only hidden.
- **What is left of a removal** is told by when it was stored. Before, nothing was reported if the passages were from before this feature, or from an earlier upload. A run could also finish the removal after something else had been decided about the document.
- **An article that was stored only in part** is compared without the passages of its earlier text. Before, the two could pass for the same article.
- **The next step** is offered for an article whose text had only been marked as outdated, and whose address was hidden later.
- **The list** also says which edition Level 2 requires if somebody has noted something else that requires the document.

Version 1.9 closes two gaps in the questions about earlier decisions:

- **An article is asked about if another copy of it was marked,** also if it had replaced an older article before. That link counted for more than what was decided about its own text. With three versions of an article, the second one could stay current without a question.
- **A new version that has the old file name again** is not asked about any more. What had replaced the old text was replaced by this one in turn, so the question named the document as its own replacement.

A sixth look led to version 1.10:

- **An earlier text that is brought back** no longer ends the removal of a later one. Before, the later text was accepted again without a question, nothing named its backup any more, and the text that came back got its reason. Deciding about what was left of a removal had the same effect if its passages were from before this feature.
- **An article that is back at its address** goes by what was decided about it there, also with a small change. Before, only the very same text did. After another article had been judged there, a removed one could be stored again with a new date.
- **An answer about an article that was judged at its address before** is about that article. Before, it counted for the address only if a notice there had been hidden in between, and the article could be found somewhere else.
- **A decision that is made while a scrape reads another address** of the article counts. Before, the copy there kept the older state.
- **A text that was judged somewhere else** is asked about, also where a person had kept nearly the same text before that.

Version 1.11 closes a gap in the check before hiding:

- **Two documents that hold the same fact** no longer both say that nothing is lost without them. Before, they did if a person had to decide about both, for example because both had been marked by hand. Whoever hid both lost the answer.

Version 1.12 closes a gap that showed when the clean-up was built into another platform:

- **Another copy of a marked text** is asked about. Before, it stayed current without a question, and search went on quoting it. The same goes for an article that another publisher shows word for word.

A seventh look led to version 1.13:

- **The check before hiding** no longer takes documents for gone that only a person can hide. Version 1.11 did, to warn about two documents with the same fact. But a run then hid others by itself although those documents were still there, and could lose an answer that way. Now a run counts only on what it hides itself, and the questions are asked again when somebody accepts a card.
- **An answer about one article** no longer ends what was said about another one at that address, such as a notice that was there in between. It holds again when that one is back.
- **An article that a person marked, hid or removed** stays so when its page shows an older text again that somebody had once kept.
- **A backup** no longer brings back an older text that was hidden or removed by itself since.
- **Every removed text** is in the list of documents with its backup. Before, an earlier one was missing if the document had another text by then.

Version 1.14 corrects the part about other platforms, after the clean-up was built into a fork that syncs a folder. Three faults showed there that another platform can have too:

- **A trial that does not reach every part of the search** says that nothing gets lost. The notes about conflicts came from a thread that did not know what was being tried.
- **An id that is made from a file's bytes** lets a removed text come back as soon as somebody opens the file and saves it again.
- **A link to what replaced a document** can come to point at the document itself. If the newer file is deleted and the older one is a copy of it, that looks like a move.

It also closes a gap that a last look found in NeuralForge:

- **Following a link** to what replaced an article no longer counts as a new decision about that article. Before, it could come after what a person had said about another article at the same address. That one was then hidden as soon as its text changed a little, although a person had kept it.
