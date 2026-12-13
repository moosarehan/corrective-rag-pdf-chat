import React, { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  BookOpen,
  Library,
  FileText,
  MessageSquare,
  Plus,
  PanelLeft,
  ChevronDown,
  Upload,
  Globe,
  Settings2,
  Send,
  FolderOpen,
  X,
  Paperclip,
  Trash2,
  Check,
  Search,
  BookMarked,
  Files,
} from "lucide-react";
import Markdown from "react-markdown";
import "@fontsource/source-sans-3/400.css";
import "@fontsource/source-sans-3/600.css";
import "@fontsource/spectral/400.css";
import "./style.css";
import { api, stream, read, save } from "./api";

const root = "/api/workspaces";
const current = () => Object.fromEntries(new URLSearchParams(location.search));
const running = new Set();
function go(w, t, view) {
  const query = new URLSearchParams();
  if (w) query.set("w", w);
  if (t) query.set("t", t);
  if (view) query.set("view", view);
  history.pushState({}, "", location.pathname + "?" + query);
  dispatchEvent(new Event("popstate"));
}
function useRoute() {
  const [r, set] = useState(current);
  useEffect(() => {
    const f = () => set(current());
    addEventListener("popstate", f);
    return () => removeEventListener("popstate", f);
  }, []);
  return r;
}
function remember(w, name) {
  const list = read("recent", []);
  save(
    "recent",
    [
      {
        id: w,
        name:
          name ||
          list.find((x) => x.id === w)?.name ||
          "Workspace " + w.slice(0, 6),
      },
      ...list.filter((x) => x.id !== w),
    ].slice(0, 40),
  );
}
function IconButton({ label, children, ...props }) {
  return (
    <button className="icon" title={label} aria-label={label} {...props}>
      {children}
    </button>
  );
}
function Modal({ title, close, children }) {
  const ref = useRef();
  useEffect(() => {
    const el = ref.current;
    el.showModal();
    return () => el.close();
  }, []);
  return (
    <dialog ref={ref} onCancel={close}>
      <header>
        <h2>{title}</h2>
        <IconButton label="Close" onClick={close}>
          <X />
        </IconButton>
      </header>
      {children}
    </dialog>
  );
}
function WorkspaceDialog({ close, done }) {
  const [name, set] = useState(""),
    [id, setId] = useState(""),
    [err, error] = useState(""),
    [busy, loading] = useState(false);
  async function submit(e) {
    e.preventDefault();
    loading(true);
    try {
      const w = id.trim() || (await api(root, "POST")).workspace_id;
      if (id.trim()) await api(root + "/" + encodeURIComponent(w) + "/threads");
      remember(w, name.trim());
      done(w);
    } catch (ex) {
      error(ex.message);
    } finally {
      loading(false);
    }
  }
  return (
    <Modal title="Open a workspace" close={close}>
      <form onSubmit={submit}>
        <label>
          Workspace name
          <input
            value={name}
            onChange={(e) => set(e.target.value)}
            placeholder="Research notes"
          />
        </label>
        <label>
          Existing workspace ID (optional)
          <input value={id} onChange={(e) => setId(e.target.value)} />
        </label>
        {err && <p role="alert">{err}</p>}
        <button className="primary" disabled={busy}>
          {id ? "Open workspace" : "Create workspace"}
        </button>
      </form>
    </Modal>
  );
}
function pages(numbers = []) {
  let ranges = [];
  for (const n of [...new Set(numbers)].sort((a, b) => a - b)) {
    const r = ranges.at(-1);
    if (r && r[1] + 1 === n) r[1] = n;
    else ranges.push([n, n]);
  }
  return numbers.length
    ? (numbers.length === 1 ? "p. " : "pp. ") +
        ranges.map(([a, b]) => (a === b ? a : a + "–" + b)).join(", ")
    : "";
}
function safeHost(value) {
  try {
    return new URL(value).hostname;
  } catch {
    return value;
  }
}
function Evidence({ items, id, close }) {
  const ref = useRef();
  useEffect(() => {
    const node = ref.current.querySelector('[data-id="' + id + '"]');
    node?.scrollIntoView({ block: "nearest" });
    ref.current.focus();
  }, [id, items]);
  return (
    <aside
      className="evidence"
      ref={ref}
      tabIndex="-1"
      onKeyDown={(e) => {
        if (e.key === "Escape") close();
      }}
      aria-label="Source evidence"
    >
      <header>
        <h2>Source evidence</h2>
        <IconButton label="Close evidence" onClick={close}>
          <X />
        </IconButton>
      </header>
      {items.map((s) => (
        <article
          key={s.id}
          data-id={s.id}
          className={s.id === id ? "active" : ""}
        >
          <small>
            {s.id} · {s.type === "pdf" ? "PDF passage" : "Web excerpt"}
          </small>
          <h3>{s.filename || s.title}</h3>
          {s.type === "pdf" ? (
            <p>
              {[s.heading_path?.join(" › "), pages(s.page_numbers)]
                .filter(Boolean)
                .join(" · ")}
            </p>
          ) : (
            /^https?:\/\//i.test(s.url) && (
              <a href={s.url} target="_blank" rel="noreferrer">
                {safeHost(s.url)}
              </a>
            )
          )}
          <blockquote>{s.text}</blockquote>
        </article>
      ))}
    </aside>
  );
}
const routes = {
  CORRECT: "Refined PDF evidence",
  AMBIGUOUS: "Partial PDF support",
  INCORRECT: "Insufficient PDF relevance",
};
const webStates = {
  used: "Web evidence used",
  disabled: "Web fallback off",
  failed: "Web search failed",
  no_results: "No useful web excerpts",
  not_needed: "Web search unnecessary",
};
function Answer({ turn, open, reask }) {
  const sources = turn.sources || [];
  function citeTree() {
    return (tree) => {
      function visit(parent) {
        if (
          !parent.children ||
          ["link", "linkReference", "code", "inlineCode"].includes(parent.type)
        )
          return;
        parent.children = parent.children.flatMap((n) => {
          if (n.type !== "text") {
            visit(n);
            return [n];
          }
          return n.value
            .split(/(\[S\d+\])/g)
            .map((v) =>
              sources.some((s) => "[" + s.id + "]" === v)
                ? {
                    type: "link",
                    url: "#citation-" + v.slice(1, -1),
                    children: [{ type: "text", value: v }],
                  }
                : { type: "text", value: v },
            );
        });
      }
      visit(tree);
    };
  }
  return (
    <article className="answer">
      <small className="by">
        <BookOpen size={15} /> FOLIO
      </small>
      {turn.answer_status === "partial" && <small>Partial answer</small>}
      <Markdown
        remarkPlugins={[citeTree]}
        components={{
          a: ({ href, children }) =>
            href?.startsWith("#citation-") &&
            sources.some((s) => s.id === href.slice(10)) ? (
              <button
                className="cite"
                onClick={(e) => open(sources, href.slice(10), e.currentTarget)}
              >
                {children}
              </button>
            ) : (
              <span>{children}</span>
            ),
        }}
      >
        {turn.answer}
      </Markdown>
      {sources.length > 0 && (
        <button
          className="textbutton"
          onClick={(e) => open(sources, sources[0].id, e.currentTarget)}
        >
          <BookMarked size={15} />
          View sources ({sources.length})
        </button>
      )}
      <details>
        <summary>How this was answered</summary>
        <strong>
          {routes[turn.verdict]} · {turn.verdict}
        </strong>
        <p>{turn.verdict_reason}</p>
        <p>{webStates[turn.web_status]}</p>
        <p>
          {turn.evidence_counts.retrieved_chunks} chunks retrieved ·{" "}
          {turn.evidence_counts.local_items_used} PDF passages and{" "}
          {turn.evidence_counts.web_items_used} web excerpts sent to generation.
        </p>
        {turn.debug && (
          <details>
            <summary>Diagnostics</summary>
            <pre>{JSON.stringify(turn.debug, null, 2)}</pre>
          </details>
        )}
      </details>
      {turn.answer_status === "insufficient_evidence" &&
        turn.web_status === "disabled" && (
          <button className="textbutton" onClick={reask}>
            Ask again with web enabled
          </button>
        )}
    </article>
  );
}
function App() {
  const route = useRoute(),
    { w, t, view } = route,
    base = w ? root + "/" + encodeURIComponent(w) : null;
  const [docs, D] = useState([]),
    [libraryKey, setLibraryKey] = useState(""),
    [threads, T] = useState([]),
    [drawer, drawerSet] = useState(false),
    [workspaceModal, wm] = useState(false),
    [notice, N] = useState(""),
    [issue, E] = useState(""),
    [uploads, U] = useState([]),
    [removing, R] = useState(null),
    [version, V] = useState(0),
    [working, W] = useState(false);
  const picker = useRef(),
    active = useRef(w),
    uploadLock = useRef(false);
  active.current = w;
  const recent = read("recent", []),
    workspaceName =
      recent.find((x) => x.id === w)?.name || "Research workspace";
  function refresh() {
    V((x) => x + 1);
  }
  useEffect(() => {
    D([]);
    T([]);
    E("");
    if (!uploadLock.current) {
      N("");
      U([]);
    }
    drawerSet(false);
  }, [base]);
  useEffect(() => {
    let valid = true;
    if (base)
      Promise.all([api(base + "/documents"), api(base + "/threads")])
        .then(([d, t]) => {
          if (valid) {
            D(d);
            T(t);
            setLibraryKey(base + ":" + version);
            remember(w);
          }
        })
        .catch((e) => valid && E(e.message));
    return () => {
      valid = false;
    };
  }, [version, base]);
  useEffect(() => {
    drawerSet(false);
  }, [w, t, view]);
  async function ensure() {
    if (w) return w;
    const { workspace_id: id } = await api(root, "POST");
    remember(id, "Research workspace");
    return id;
  }
  async function newChat() {
    try {
      const id = await ensure();
      const th = await api(root + "/" + id + "/threads", "POST", {
        title: "New chat",
      });
      go(id, th.thread_id);
      refresh();
    } catch (e) {
      E(e.message);
    }
  }
  async function upload(list) {
    if (!list?.length || uploadLock.current) return;
    uploadLock.current = true;
    W(true);
    const files = [...list];
    try {
      const id = await ensure();
      go(id, t, "documents");
      U(files.map((f) => f.name));
      N("Uploading and indexing PDFs…");
      const form = new FormData();
      files.forEach((f) => form.append("files", f));
      const result = await api(root + "/" + id + "/documents", "POST", form);
      const good = result.filter((d) => d.thread_id);
      for (const d of good) save("scope:" + d.thread_id, [d.document_id]);
      if (active.current === id) {
        const failed = result.filter((d) => d.status === "failed");
        N(
          [
            good.length + " PDF chats ready",
            ...failed.map((d) => d.filename + " — " + d.error),
          ].join(" · "),
        );
        if (good.length) go(id, good[0].thread_id);
        refresh();
      }
    } catch (e) {
      E(e.message);
    } finally {
      W(false);
      U([]);
      uploadLock.current = false;
      if (picker.current) picker.current.value = "";
    }
  }
  async function remove() {
    try {
      await api(base + "/documents/" + removing.document_id, "DELETE");
      R(null);
      refresh();
      N("Document deleted. Saved citations remain available.");
    } catch (e) {
      E(e.message);
    }
  }
  const indexed = docs.filter((d) => d.status === "indexed"),
    title = threads.find((x) => x.thread_id === t)?.title || "New chat";
  return (
    <div className="shell">
      {drawer && (
        <button
          className="scrim"
          aria-label="Close navigation"
          onClick={() => drawerSet(false)}
        />
      )}
      <aside className={"sidebar " + (drawer ? "shown" : "")}>
        <div className="brand">
          <span>
            <BookOpen />
          </span>
          Folio
        </div>
        <div className="sidebody">
          <label className="sidecap" htmlFor="workselect">
            Recent workspaces
          </label>
          <div className="workspace">
            <Library size={18} />
            <select
              id="workselect"
              value={w || ""}
              onChange={(e) =>
                e.target.value === "new" ? wm(true) : go(e.target.value)
              }
            >
              <option value="" disabled>
                Select workspace
              </option>
              {(w && !recent.some((x) => x.id === w)
                ? [...recent, { id: w, name: workspaceName }]
                : recent
              ).map((x) => (
                <option key={x.id} value={x.id}>
                  {x.name}
                </option>
              ))}
              <option value="new">New or existing workspace…</option>
            </select>
            <ChevronDown size={15} />
          </div>
          <button className="primary wide" onClick={newChat}>
            <Plus size={17} />
            New chat
          </button>
          <button
            className={"navrow " + (view === "documents" ? "selected" : "")}
            onClick={() => go(w || "", t, "documents")}
          >
            <Files />
            Documents <span>{indexed.length}</span>
          </button>
          <div className="sidecap historylabel">Chat history</div>
          {threads.length ? (
            threads.map((th) => (
              <button
                className={
                  "navrow thread " +
                  (t === th.thread_id && view !== "documents" ? "selected" : "")
                }
                key={th.thread_id}
                title={th.title}
                onClick={() => go(w, th.thread_id)}
              >
                <MessageSquare />
                <b>{th.title}</b>
              </button>
            ))
          ) : (
            <p className="asidehint">Your saved chats appear here.</p>
          )}
        </div>
        <button className="workspaceAdd" onClick={() => wm(true)}>
          <Plus size={16} />
          New workspace
        </button>
      </aside>
      <main>
        <header className="top">
          <IconButton label="Open navigation" onClick={() => drawerSet(true)}>
            <PanelLeft />
          </IconButton>
          <Library size={16} />
          <span>{workspaceName}</span>
          <i>/</i>
          <strong>
            {view === "documents" ? "Documents" : t ? title : "New chat"}
          </strong>
          <button
            className="toplib"
            onClick={() => go(w || "", t, "documents")}
          >
            <FolderOpen size={16} />
            Library
          </button>
        </header>
        {issue && (
          <div className="alert" role="alert">
            {issue}
            <button
              onClick={() => {
                E("");
                refresh();
              }}
            >
              Dismiss
            </button>
          </div>
        )}
        {notice && (
          <div className="notice" role="status">
            {notice}
            <IconButton label="Dismiss notice" onClick={() => N("")}>
              <X size={14} />
            </IconButton>
          </div>
        )}
        <input
          type="file"
          hidden
          ref={picker}
          multiple
          accept=".pdf,application/pdf"
          onChange={(e) => upload(e.target.files)}
        />
        {view === "documents" ? (
          <section
            className="library"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              upload(e.dataTransfer.files);
            }}
          >
            <small className="eyebrow">
              <Library size={15} /> WORKSPACE LIBRARY
            </small>
            <h1>Documents</h1>
            <p>Manage the PDFs available to your chats.</p>
            <button
              className="drop"
              disabled={working}
              onClick={() => picker.current.click()}
            >
              <Upload />
              Drop PDFs here or choose files
            </button>
            {uploads.map((n, i) => (
              <p key={i} role="status">
                {n} · Indexing PDF…
              </p>
            ))}
            {docs.map((d) => (
              <article className="doc" key={d.document_id}>
                <FileText />
                <div>
                  <strong>{d.filename}</strong>
                  <small>
                    {d.status}
                    {d.error ? " · " + d.error : ""}
                    {d.skipped_pages?.length
                      ? " · Skipped pages " + d.skipped_pages.join(", ")
                      : ""}
                  </small>
                </div>
                {d.status === "indexed" && (
                  <button
                    onClick={async () => {
                      try {
                        let id = t;
                        if (!id)
                          id = (
                            await api(base + "/threads", "POST", {
                              title: d.filename,
                            })
                          ).thread_id;
                        save("scope:" + id, [d.document_id]);
                        go(w, id);
                        refresh();
                      } catch (e) {
                        E(e.message);
                      }
                    }}
                  >
                    Use in chat
                  </button>
                )}
                <IconButton label={"Delete " + d.filename} onClick={() => R(d)}>
                  <Trash2 size={16} />
                </IconButton>
              </article>
            ))}
          </section>
        ) : (
          <Chat
            key={(w || "") + ":" + (t || "")}
            {...{ w, t, base, title, docs, indexed, ensure, refresh }}
            upload={() => picker.current.click()}
            drop={upload}
            scopeReady={!base || libraryKey === base + ":" + version}
            working={working}
          />
        )}
      </main>
      {workspaceModal && (
        <WorkspaceDialog
          close={() => wm(false)}
          done={(id) => {
            wm(false);
            go(id);
            refresh();
          }}
        />
      )}
      {removing && (
        <Modal title="Delete document?" close={() => R(null)}>
          <p>
            Future questions will exclude <strong>{removing.filename}</strong>.
            Saved answers keep their citations.
          </p>
          <button className="danger" onClick={remove}>
            Delete document
          </button>
        </Modal>
      )}
    </div>
  );
}

function Chat({
  w,
  t,
  base,
  title,
  docs,
  indexed,
  ensure,
  refresh,
  upload,
  drop,
  working,
  scopeReady,
}) {
  const [messages, M] = useState([]),
    [loaded, L] = useState(!t),
    [draft, Q] = useState(read("draft:" + t, "")),
    [web, B] = useState(false),
    [debug, G] = useState(false),
    [scope, S] = useState(read("scope:" + t, null)),
    [options, O] = useState(""),
    [pending, P] = useState(read("pending:" + t, null)),
    [busy, H] = useState(running.has(t)),
    [stage, J] = useState(""),
    [partial, A] = useState(""),
    [err, E] = useState(""),
    [evidence, F] = useState(null);
  const input = useRef(),
    end = useRef(),
    origin = useRef(),
    scroll = useRef(),
    follow = useRef(true),
    alive = useRef(true),
    lock = useRef(false);
  const url = base + "/threads/" + t + "/messages";
  useEffect(() => {
    alive.current = true;
    let valid = true;
    async function load() {
      if (!t) return;
      try {
        const rows = await api(url);
        if (!valid) return;
        M(rows);
        L(true);
        const p = read("pending:" + t, null);
        if (
          p &&
          rows.some((r) => r.client_message_id === p.client_message_id)
        ) {
          save("pending:" + t, null);
          P(null);
        }
        H(running.has(t));
      } catch (ex) {
        if (valid) E(ex.message);
      }
    }
    load();
    const update = (e) => {
      if (e.detail === t) load();
    };
    addEventListener("folio-turn", update);
    return () => {
      valid = false;
      alive.current = false;
      removeEventListener("folio-turn", update);
    };
  }, [url]);
  useEffect(() => {
    if (follow.current && scroll.current && !evidence)
      scroll.current.scrollTop = scroll.current.scrollHeight;
  }, [messages, partial, stage]);
  function edit(q) {
    Q(q);
    save("draft:" + t, q);
  }
  function choose(v) {
    S(v);
    save("scope:" + t, v);
  }
  const activeIds = indexed.map((d) => d.document_id),
    selected =
      scope === null ? null : scope.filter((id) => activeIds.includes(id));
  async function send(body) {
    if (lock.current || running.has(t)) return;
    if (!t) {
      lock.current = true;
      try {
        const id = await ensure();
        const th = await api(root + "/" + id + "/threads", "POST", {
          title: body.question.slice(0, 100),
        });
        save("draft:" + th.thread_id, body.question);
        save("pending:" + th.thread_id, body);
        save("autostart:" + th.thread_id, true);
        go(id, th.thread_id);
        refresh();
      } catch (ex) {
        E(ex.message);
      } finally {
        lock.current = false;
      }
      return;
    }
    lock.current = true;
    running.add(t);
    H(true);
    P(body);
    save("pending:" + t, body);
    E("");
    A("");
    J("Connecting");
    edit("");
    O("");
    requestAnimationFrame(() => end.current?.scrollIntoView({ block: "end" }));
    try {
      await stream(url, body, (event) => {
        if (!alive.current) return;
        if (event.type === "stage") J(event.value);
        if (event.type === "draft") A(event.value);
      });
      save("pending:" + t, null);
      if (alive.current) {
        P(null);
        A("");
      }
      refresh();
    } catch (ex) {
      if (alive.current) E(ex.message);
    } finally {
      lock.current = false;
      running.delete(t);
      if (alive.current) H(false);
      dispatchEvent(new CustomEvent("folio-turn", { detail: t }));
    }
  }
  useEffect(() => {
    if (t && loaded && read("autostart:" + t, false)) {
      save("autostart:" + t, false);
      const body = read("pending:" + t, null);
      if (body) send(body);
    }
  }, [t, loaded]);
  function submit(q = draft, allow = web) {
    if (!q.trim() || busy || !loaded || !scopeReady) return;
    send({
      question: q.trim(),
      allow_web: allow,
      debug,
      client_message_id: crypto.randomUUID(),
      ...(selected === null ? {} : { document_ids: selected }),
    });
  }
  function open(items, id, button) {
    origin.current = button;
    F({ items, id });
  }
  const empty = !messages.length && !pending;
  return (
    <div className="chatlayout">
      <section className="chat">
        <div
          className="scroll"
          ref={scroll}
          onScroll={() => {
            const el = scroll.current;
            follow.current =
              el.scrollHeight - el.scrollTop - el.clientHeight < 90;
          }}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            drop(e.dataTransfer.files);
          }}
        >
          <div className="reading">
            {!loaded && !err && <p role="status">Loading conversation…</p>}
            {empty && loaded ? (
              <div className="empty">
                <div className="bookart" aria-hidden="true">
                  <span />
                  <span />
                  <span>
                    <BookOpen size={33} strokeWidth={1.4} />
                  </span>
                </div>
                <small className="eyebrow">PDF NOTEBOOK</small>
                <h1>
                  {t && title !== "New chat" ? title : "Start a conversation"}
                </h1>
                <p>
                  {indexed.length
                    ? "Ask a question about your PDFs. Follow the citations to read the source passages."
                    : "Bring your PDFs into one workspace. Ask questions and trace each answer back to its source."}
                </p>
                <button className="primary" onClick={upload} disabled={working}>
                  <Upload size={16} />
                  Upload PDFs
                </button>
                {indexed.length > 0 && (
                  <div className="suggest">
                    {[
                      "Summarize the main findings.",
                      "Compare the key ideas.",
                    ].map((q) => (
                      <button
                        key={q}
                        onClick={() => {
                          edit(q);
                          input.current.focus();
                        }}
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              messages.map((m, i) =>
                m.role === "user" ? (
                  <article className="user" key={i}>
                    <small className="by">YOU</small>
                    <p>{m.content}</p>
                  </article>
                ) : (
                  <Answer
                    key={i}
                    turn={m}
                    open={open}
                    reask={() => submit(messages[i - 1].content, true)}
                  />
                ),
              )
            )}
            {pending && (
              <>
                <article className="user">
                  <small className="by">YOU</small>
                  <p>{pending.question}</p>
                </article>
                {busy ? (
                  <article className="answer">
                    <small className="by">
                      <BookOpen size={15} /> FOLIO
                    </small>
                    <p role="status">{stage || "Working"}…</p>
                    {partial && (
                      <div className="drafttext">
                        <small>Draft · checking citations</small>
                        <p>{partial}</p>
                      </div>
                    )}
                  </article>
                ) : (
                  <div className="retry">
                    <p>This turn has an unconfirmed response.</p>
                    <button onClick={() => send(pending)}>
                      Retry same message
                    </button>
                    <button
                      onClick={() => {
                        edit(pending.question);
                        save("pending:" + t, null);
                        P(null);
                      }}
                    >
                      Edit as new message
                    </button>
                  </div>
                )}
              </>
            )}
            {err && (
              <p className="alert" role="alert">
                {err}
              </p>
            )}
            <div ref={end} />
          </div>
        </div>
        <div className="composerarea">
          <span className="sr-only" role="status">
            {!busy && messages.length
              ? "Conversation loaded. " + messages.length + " messages."
              : ""}
          </span>
          <div className="composer">
            <textarea
              aria-label="Question"
              ref={input}
              rows="2"
              value={draft}
              onChange={(e) => edit(e.target.value)}
              onKeyDown={(e) => {
                if (
                  e.key === "Enter" &&
                  !e.shiftKey &&
                  !e.nativeEvent.isComposing
                ) {
                  e.preventDefault();
                  if (!pending) submit();
                }
              }}
              placeholder="Ask a question about your PDFs…"
            />
            <div className="toolbar">
              <button
                className={"chip " + (options === "scope" ? "on" : "")}
                onClick={() => O(options === "scope" ? "" : "scope")}
                aria-expanded={options === "scope"}
              >
                <Paperclip />
                {selected === null
                  ? "All indexed PDFs"
                  : selected.length + " selected"}
                <ChevronDown size={12} />
              </button>
              <button
                className={"chip " + (web ? "on" : "")}
                aria-pressed={web}
                onClick={() => B(!web)}
                title="Allow web search when PDF evidence is weak or incomplete"
              >
                <Globe />
                Web fallback
              </button>
              <IconButton
                label="Diagnostics settings"
                onClick={() => O(options === "debug" ? "" : "debug")}
              >
                <Settings2 size={17} />
              </IconButton>
              <button
                className="send"
                aria-label="Send question"
                disabled={!draft.trim() || busy || !!pending || !loaded || !scopeReady}
                onClick={() => submit()}
              >
                <Send size={17} />
              </button>
            </div>
            {options && (
              <div className="popover">
                {options === "debug" ? (
                  <label>
                    <input
                      type="checkbox"
                      checked={debug}
                      onChange={(e) => G(e.target.checked)}
                    />
                    Include retrieval diagnostics
                  </label>
                ) : (
                  <>
                    <strong>Search scope</strong>
                    <label>
                      <input
                        type="checkbox"
                        checked={selected === null}
                        onChange={() => choose(selected === null ? [] : null)}
                      />
                      All indexed PDFs
                    </label>
                    {indexed.map((d) => (
                      <label key={d.document_id}>
                        <input
                          type="checkbox"
                          checked={!!selected?.includes(d.document_id)}
                          onChange={(e) =>
                            choose(
                              e.target.checked
                                ? [...(selected || []), d.document_id]
                                : selected.filter((x) => x !== d.document_id),
                            )
                          }
                        />
                        {d.filename}
                      </label>
                    ))}
                  </>
                )}
                <button onClick={() => O("")}>Done</button>
              </div>
            )}
          </div>
          <small className="hint">
            Enter to send · Shift + Enter for a new line
          </small>
        </div>
      </section>
      {evidence && (
        <Evidence
          {...evidence}
          close={() => {
            F(null);
            origin.current?.focus();
          }}
        />
      )}
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
