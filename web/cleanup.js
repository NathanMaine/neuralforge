/* Data clean-up on the dashboard: the approval list and the stored documents.

   Titles and quotes come out of documents. They are only ever set as text, never as HTML. */

(function () {
    "use strict";

    const MOST_ROWS = 200;

    const WHY = {
        "withdrawn": "Its publisher withdrew it",
        "replaced": "It was replaced",
        "draft": "It is a draft",
        "stored twice": "The same text is stored twice",
        "no longer applies": "It no longer applies",
    };
    // These quote a document. The others say in their own words what they found.
    const QUOTES = ["withdrawal notice", "replacement notice", "draft", "model"];
    // What a suggestion asks, and what the two answers are called.
    const ASKS = {
        back: ["Bring it back?", "Bring it back", "Leave it hidden"],
        outdated: ["Mark it as outdated?", "Mark as outdated", "Keep as it is"],
        hidden: ["Hide it from search and chat?", "Hide it", "Keep as it is"],
        removed: ["Remove it from the database?", "Remove it", "Keep it hidden"],
        leftovers: ["Remove what an earlier upload left behind?", "Remove these passages", "Keep them"],
    };

    const byId = (id) => document.getElementById(id);
    let documents = [];
    let questions = [];  // the question sets, which are asked again before a document is hidden

    // --- Building blocks ---

    /** An element. Text among *children* stays text, whatever it contains. */
    function el(tag, properties, ...children) {
        const node = Object.assign(document.createElement(tag), properties);
        node.append(...children.filter((child) => child));
        return node;
    }

    async function call(method, path, body) {
        let reply;
        try {
            reply = await fetch(path, {
                method,
                headers: body ? { "Content-Type": "application/json" } : {},
                body: body ? JSON.stringify(body) : undefined,
            });
        } catch {
            throw new Error("NeuralForge does not answer. Check that it is running.");
        }
        const found = await reply.json().catch(() => ({}));
        if (!reply.ok) {
            throw new Error(typeof found.detail === "string" ? found.detail : `The request failed: ${reply.status}.`);
        }
        return found;
    }

    const asked = {};

    /** What *path* gives now, or nothing if it was asked for again before the reply came. */
    async function latest(path) {
        const request = asked[path] = (asked[path] || 0) + 1;
        try {
            const found = await call("GET", path);
            return request === asked[path] ? found : null;
        } catch (error) {
            if (request === asked[path]) throw error;
            return null;
        }
    }

    const times = (count, one, more) => `${count} ${count === 1 ? one : more || one + "s"}`;
    const minute = (at) => at.slice(0, 16).replace("T", " ");

    /** Sets a text that is read out whenever it is set. */
    function say(id, text) {
        const node = byId(id);
        if (node.textContent !== text) node.textContent = text;
    }

    /** Moves the focus to *node* if what had it is gone. */
    function refocus(node, options) {
        if (document.activeElement === document.body) node.focus(options);
    }

    /** What can have the focus in an entry and is made again with it. */
    const parts = (entry) => [entry, ...entry.querySelectorAll("button")];

    /** Shows the entries that *make* gives in *list*. What has the focus keeps it when it moves, and
        passes it on to the same part of its entry when that was made again. A field of a form that is
        hidden by now passes it on to the line that says why, where typing on changes nothing. */
    function fill(list, make) {
        const focused = document.activeElement;
        const entry = focused.closest("[data-entry]");
        const nodes = make();
        if (nodes.length === list.children.length && nodes.every((node, at) => node === list.children[at])) return;
        list.replaceChildren(...nodes);
        refocus(focused, { preventScroll: true });
        const again = entry && nodes.find((node) => node.dataset.entry === entry.dataset.entry);
        const same = again && (parts(again)[parts(entry).indexOf(focused)] || again.querySelector("form [role=alert]"));
        if (same) refocus(same, { preventScroll: true });
    }

    /** A line of facts: what it is called, and each value on a line of its own. */
    function fact(name, ...values) {
        const shown = values.filter((value) => value);
        return shown.length ? [el("dt", {}, name), el("dd", {}, ...shown.map((value) => el("div", {}, value)))] : [];
    }

    /** Runs *work* for a button. What went wrong is said beside it, or *elsewhere* if it is gone by then. */
    async function attempt(buttons, problem, elsewhere, work) {
        const focused = document.activeElement;
        const instead = byId(elsewhere);
        buttons.forEach((button) => { button.disabled = true; });
        problem.textContent = instead.textContent = "";
        try {
            await work();
        } catch (error) {
            await changed();  // the server can know something that this page does not show yet
            if (problem.isConnected) {
                problem.textContent = error.message;
            } else {
                instead.textContent = `${problem.closest("[data-entry]").ariaLabel}: ${error.message}`;
                refocus(instead);
            }
        } finally {
            buttons.forEach((button) => { button.disabled = false; });
            refocus(focused);
        }
    }

    // --- What replaced a document ---

    const oneLine = (text) => text.replace(/\s+/g, " ").trim();  // as a field shows it
    const label = (entry) => oneLine(`${entry.title} (${entry.source}, ${entry.creator})`);

    const newerTitle = (entry) => entry.replaced_by ? oneLine(entry.replaced_by.title) : "";

    /** Shows *text* in *field*, unless somebody has typed something else there. */
    function enter(field, text) {
        if (field.value === field.defaultValue) field.value = text;
        field.defaultValue = text;
    }

    /** A field for a document in the library, or for the name of one that is kept elsewhere. */
    function newerField() {
        const field = el("input", { type: "text", maxLength: 300, autocomplete: "off" });
        field.setAttribute("list", "cleanup-titles");
        field.addEventListener("focus", () => { if (!documents.length) loadDocuments().catch(() => {}); });
        return field;
    }

    /** What was entered in *field*, for the server, or nothing if it is as it was. */
    function corrected(field) {
        if (field.value === field.defaultValue) return {};
        const text = oneLine(field.value);
        const entry = documents.find((one) => label(one) === text);
        return { replaced_by: entry ? { creator: entry.creator, source: entry.source } : text || null };
    }

    // --- The approval list ---

    function citing(citedBy) {
        if (!citedBy) return ["Not checked: this document has no number to look for"];
        const found = Object.entries(citedBy).map(([title, count]) => `${title}, ${times(count, "time")}`);
        return found.length ? found : ["No current document"];
    }

    function suggestionCard(suggestion, before) {
        const [asks, accept, keep] = ASKS[suggestion.propose];
        const correct = suggestion.propose === "outdated" && (before?.querySelector("input") || newerField());
        if (correct) enter(correct, newerTitle(suggestion));
        const isQuote = suggestion.evidence && suggestion.propose !== "back" && QUOTES.includes(suggestion.found_by);
        const problem = el("p", { className: "cleanup-problem", role: "alert" });
        const waits = el("p", { className: "cleanup-waits", role: "status" });
        const yes = el("button", { className: "main-btn", type: "button" }, accept);
        const no = el("button", { className: "quiet-btn", type: "button" }, keep);

        const answer = (body) => attempt([yes, no], problem, "cleanup-answer-problem", async () => {
            if (questions.length && suggestion.propose === "hidden" && body.answer === "accept") {
                waits.textContent = "Checking once more what would get lost. This can take a few seconds.";
            }
            try {
                await call("POST", `/api/cleanup/suggestions/${suggestion.id}`, body);
            } finally {
                waits.textContent = "";
            }
            const cards = byId("cleanup-suggestions").children;
            const place = [...cards].indexOf(card);
            await changed();
            refocus(cards[Math.min(place, cards.length - 1)] || byId("cleanup-status"));
        });
        yes.addEventListener("click", () => {
            const removes = suggestion.propose === "removed" || suggestion.propose === "leftovers";
            if (removes && !confirm(
                `Remove passages of "${suggestion.title}" from the database? A backup is kept, so this can be undone.`)) {
                return;
            }
            answer({ answer: "accept", ...(correct ? corrected(correct) : {}) });
        });
        no.addEventListener("click", () => answer({ answer: "keep" }));

        const card = el("article", { className: "suggestion", ariaLabel: suggestion.title, tabIndex: -1 },
            el("h3", {}, suggestion.title),
            el("p", { className: "suggestion-file" }, `${suggestion.source}, ${suggestion.creator}`),
            el("p", { className: "suggestion-asks" }, asks),
            el("dl", { className: "facts" },
                ...fact("Why", WHY[suggestion.reason]),
                ...(correct || !suggestion.replaced_by ? [] : fact("Replaced by", suggestion.replaced_by.title)),
                ...fact("Evidence", isQuote ? `\u201c${suggestion.evidence}\u201d` : suggestion.evidence,
                    isQuote && `From ${suggestion.evidence_from}`,
                    suggestion.found_by === "model" && "Found by the chat model, which can be wrong"),
                ...fact("Still required for", suggestion.required_for),
                ...(suggestion.propose === "leftovers" ? [] : fact("Named by", ...citing(suggestion.cited_by))),
                ...fact("Good to know", ...suggestion.notes)),
            correct && el("label", { className: "cleanup-field" }, "Replaced by", correct),
            el("div", { className: "cleanup-actions" }, yes, no),
            waits, problem);
        return card;
    }

    /** Makes an element for each entry, once: one stays as long as what it shows does. After a change
        *make* also gets the old one, so that a refresh does not wipe what somebody is typing in it.
        *nameOf* gives what tells one entry from the others. */
    function keeper(make, nameOf) {
        let made = new Map();
        const name = (entry) => JSON.stringify(nameOf(entry));
        return {
            of(entry) {
                const shows = JSON.stringify(entry);
                const before = made.get(name(entry));
                if (before?.shows === shows) return before.node;
                const node = make(entry, before?.node);
                node.dataset.entry = name(entry);
                made.set(name(entry), { shows, node });
                return node;
            },
            forget(allBut) {
                const still = new Set(allBut.map(name));
                made = new Map([...made].filter(([one]) => still.has(one)));
            },
        };
    }

    const cards = keeper(suggestionCard, (one) => [one.creator, one.source, one.propose]);

    function showSuggestions(suggestions) {
        cards.forget(suggestions);
        fill(byId("cleanup-suggestions"), () => suggestions.map(cards.of));
    }

    // --- The state of the clean-up ---

    function lastRun(report) {
        if (!report) return "No run yet.";
        const did = [
            report.marked.length && `${times(report.marked.length, "document")} marked as outdated`,
            report.hidden.length && `${times(report.hidden.length, "document")} hidden`,
        ].filter(Boolean).join(" and ");
        return `Last run ${minute(report.finished_at)}: ${times(report.documents, "document")} checked, ` +
            `${did || "nothing changed"}.`;
    }

    function mayRunAlone(auto) {
        if (!auto.length) return "Every step asks you first.";
        return auto.includes("hide")
            ? "Marking and hiding can run on their own. Removing always asks you."
            : "Marking can run on its own. Hiding and removing ask you.";
    }

    function showState(found) {
        questions = found.settings.questions;
        const [report] = found.reports;
        const waiting = found.suggestions.length;
        const button = byId("cleanup-run");
        if (found.running && document.activeElement === button) byId("cleanup-status").focus();
        button.disabled = found.running;
        button.textContent = found.running ? "Running" : "Run now";
        say("cleanup-status", [
            found.running ? "A run is going on." : lastRun(report),
            waiting ? `${times(waiting, "suggestion waits", "suggestions wait")} for your answer.`
                : report && "Nothing waits for your answer.",
            found.next_run ? `Next run ${minute(found.next_run)}, server time.` : "No weekly run is planned.",
            mayRunAlone(found.settings.auto),
        ].filter(Boolean).join(" "));

        const said = report ? [
            ...report.problems,
            ...report.marked.map((title) => `Marked as outdated: ${title}`),
            ...report.hidden.map((title) => `Hidden: ${title}`),
            ...Object.entries(report.required).map(([title, by]) => `Kept, because ${by} requires it: ${title}`),
        ] : [];
        byId("cleanup-report").replaceChildren(...said.map((line) => el("li", {}, line)));
        showSuggestions(found.suggestions);
    }

    let running = false;
    let timer;

    /** Shows the state, and again after a while if a run is going on or this failed. */
    async function loadState() {
        try {
            const found = await latest("/api/cleanup");
            if (!found) return;
            showState(found);
            if (running && !found.running) showChanges();
            running = found.running;
            if (running) loadStateIn(2000);
        } catch (error) {
            say("cleanup-status", error.message);
            loadStateIn(5000);
        }
    }

    function loadStateIn(milliseconds) {
        clearTimeout(timer);
        timer = setTimeout(loadState, milliseconds);
    }

    /** Shows the documents again, and tells the rest of the page. */
    function showChanges() {
        document.dispatchEvent(new Event("library-changed"));
        return byId("cleanup-documents").open || documents.length ? showLibrary() : null;
    }

    const changed = () => Promise.all([loadState(), showChanges()]);

    // --- The stored documents ---

    function details(entry) {
        const [other, ...more] = entry.also_at;
        return [
            entry.reason && WHY[entry.reason],
            entry.replaced_by && `Replaced by ${entry.replaced_by.title}`,
            entry.required_for && `Still required for ${entry.required_for}`,
            entry.left_behind && `${times(entry.left_behind, "passage")} of an earlier upload`,
            other && `Also at ${other}${more.length ? ` and ${more.length} more` : ""}`,
            entry.backup && `Backup ${entry.backup}`,
        ].filter(Boolean).map((line) => el("div", { className: "row-detail" }, line));
    }

    /** The form that changes one document, in place of its button. A new row for it takes this over. */
    function editor(entry) {
        const state = el("select", {}, ...["current", "outdated", "hidden"].map(
            (value) => el("option", { value }, value[0].toUpperCase() + value.slice(1))));
        const newer = newerField();
        const required = el("input", { type: "text", maxLength: 100 });
        const onlyIfOutdated = [
            el("label", { className: "cleanup-field" }, "Replaced by", newer),
            el("label", { className: "cleanup-field" }, "Still required for", required)];
        const show = () => onlyIfOutdated.forEach((field) => { field.hidden = state.value === "current"; });
        state.addEventListener("change", show);
        const problem = el("p", { className: "cleanup-problem", role: "alert", tabIndex: -1 });
        const save = el("button", { className: "main-btn", type: "submit" });
        const cancel = el("button", { className: "quiet-btn", type: "button" }, "Cancel");

        const offered = (one) => one.state === "removed" ? "outdated" : one.state;
        /** Shows the document as it is *now*, except where something else was entered. */
        function fillIn(now) {
            if (state.value === offered(entry)) state.value = offered(now);
            enter(newer, newerTitle(now));
            enter(required, now.required_for || "");
            save.textContent = now.state === "removed" ? "Bring back" : "Save";
            show();
            entry = now;
        }
        state.value = offered(entry);
        fillIn(entry);

        function close() {
            const button = form.parentNode.querySelector("button");
            form.remove();
            button.hidden = false;
            button.focus();
        }
        cancel.addEventListener("click", close);
        function follow(now) {
            fillIn(now);
            problem.textContent = "This document has changed since you opened this.";
        }
        const form = el("form", { className: "cleanup-editor", follow },
            el("label", { className: "cleanup-field" }, "State", state), ...onlyIfOutdated,
            el("div", { className: "cleanup-actions" }, save, cancel), problem);
        form.addEventListener("submit", (event) => {
            event.preventDefault();
            const change = {
                creator: entry.creator, source: entry.source, state: state.value, decided_at: entry.decided_at };
            if (entry.backup) change.backup = entry.backup;
            if (entry.stored_at) change.stored_at = entry.stored_at;
            if (state.value !== "current") {
                Object.assign(change, corrected(newer));
                if (required.value !== required.defaultValue) change.required_for = required.value;
            }
            attempt([save, cancel], problem, "cleanup-change-problem", async () => {
                await call("PATCH", "/api/documents", change);
                close();
                await changed();
                const now = documents.find((one) => one.creator === entry.creator && one.source === entry.source);
                const button = now && rows.of(now).querySelector("button");
                refocus(button && button.isConnected ? button : byId("cleanup-count"));
            });
        });
        return form;
    }

    function row(entry, before) {
        const open = el("button", { className: "quiet-btn", type: "button" },
            entry.state === "removed" ? "Bring back" : "Change");
        const line = el("div", { className: "document-row", role: "group", ariaLabel: entry.title || entry.source },
            el("div", { className: "row-about" },
                el("div", {}, entry.title || entry.source),
                el("div", { className: "row-detail" }, `${entry.source}, ${entry.creator}`),
                ...details(entry)),
            el("span", { className: `state state-${entry.state}` }, entry.state),
            open);
        const edit = (form) => {
            open.hidden = true;
            line.append(form);
        };
        open.addEventListener("click", () => {
            edit(editor(entry));
            line.querySelector("select").focus();
        });
        const form = before?.querySelector("form");
        if (form) {
            form.follow(entry);
            edit(form);
        }
        return line;
    }

    /** What was removed and has no entry of its own can only come back as it was: what an earlier upload
        left behind, beside its document, and an earlier text, once nothing else is stored under its name. */
    function removedPassages(entry) {
        const problem = el("p", { className: "cleanup-problem", role: "alert" });
        const back = el("button", { className: "quiet-btn", type: "button" }, "Bring back");
        back.addEventListener("click", () => attempt([back], problem, "cleanup-change-problem", async () => {
            await call("PATCH", "/api/documents", {
                creator: entry.creator, source: entry.source, state: "current", backup: entry.backup });
            await changed();
            refocus(byId("cleanup-count"));
        }));
        return el("div", { className: "document-row", role: "group", ariaLabel: entry.title || entry.source },
            el("div", { className: "row-about" }, el("div", {}, entry.title || entry.source),
                el("div", { className: "row-detail" }, `${entry.source}, ${entry.creator}`),
                el("div", { className: "row-detail" }, entry.found_by === "left behind" ? entry.evidence
                    : `An earlier text, removed on ${entry.decided_at.slice(0, 10)}`),
                ...details(entry)),
            el("span", { className: "state state-removed" }, "removed"), back, problem);
    }

    let passages = [];
    const rows = keeper(row, (one) => [one.creator, one.source]);
    const passageRows = keeper(removedPassages, (one) => [one.creator, one.source, one.backup]);

    function showDocuments() {
        const words = byId("cleanup-filter").value.toLowerCase().split(/\s+/).filter(Boolean);
        const state = byId("cleanup-state").value;
        const wanted = (entry) => (!state || entry.state === state) &&
            words.every((word) => [label(entry), ...entry.also_at].join(" ").toLowerCase().includes(word));
        const found = [...documents.filter(wanted).map((entry) => () => rows.of(entry)),
            ...passages.filter(wanted).map((entry) => () => passageRows.of(entry))];
        say("cleanup-count", found.length > MOST_ROWS
            ? `${MOST_ROWS} of ${found.length} shown. Type a few words to find the others.`
            : times(found.length, "document"));
        fill(byId("cleanup-rows"), () => found.slice(0, MOST_ROWS).map((make) => make()));
    }

    async function loadDocuments() {
        const found = await latest("/api/documents");
        if (!found) return;
        documents = found.documents;
        passages = found.removed_passages;
        rows.forget(documents);
        passageRows.forget(passages);
        byId("cleanup-titles").replaceChildren(...documents.filter((entry) => entry.state !== "removed")
            .map((entry) => el("option", { value: label(entry) })));
        showDocuments();
    }

    /** Loads the documents again. If that fails, their count says so. */
    const showLibrary = () => loadDocuments().catch((error) => say("cleanup-count", error.message));

    // --- Start ---

    byId("cleanup-run").addEventListener("click", async () => {
        try {
            await call("POST", "/api/cleanup/run");
        } catch (error) {
            say("cleanup-status", error.message);
            loadStateIn(5000);
            return;
        } finally {
            running = true;  // also if it is over before the next look
        }
        loadState();
    });
    byId("cleanup-documents").addEventListener("toggle", (event) => {
        if (!event.target.open) return;
        say("cleanup-count", "Loading");
        showLibrary();
    });
    byId("cleanup-filter").addEventListener("input", showDocuments);
    byId("cleanup-state").addEventListener("change", showDocuments);
    loadState();
})();
