let csrfToken = "";
    let currentUser = null;
    let currentConversationId = null;

    async function api(url, options = {}) {
      const headers = new Headers(options.headers || {});
      if (csrfToken && options.method && options.method !== "GET") {
        headers.set("x-csrf-token", csrfToken);
      }
      if (options.body && !(options.body instanceof FormData) && !headers.has("content-type")) {
        headers.set("content-type", "application/json");
      }
      const response = await fetch(url, { ...options, headers });
      if (response.status === 401) {
        window.location.assign("/login");
        throw new Error("Please sign in again.");
      }
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "Request failed.");
      return result;
    }

    function showPanel(panelId) {
      document.querySelectorAll(".panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === panelId);
      });
      document.querySelectorAll(".tab").forEach((tab) => {
        tab.classList.toggle("active", tab.dataset.panel === panelId);
      });
      if (panelId === "history-panel") loadHistory();
      if (panelId === "admin-panel" && currentUser.role === "admin") {
        loadAdminSummary().catch((error) => {
          document.querySelector("#usage-summary").textContent = error.message;
        });
        loadChromaRecords().catch((error) => {
          document.querySelector("#chroma-status").textContent = error.message;
          document.querySelector("#chroma-status").classList.add("error");
        });
      }
    }

    function addMessage(role, content, usage = null) {
      const message = document.createElement("div");
      message.className = `message ${role}`;
      message.textContent = content;
      if (role === "assistant") {
        const tokens = document.createElement("small");
        tokens.className = "tokens";
        tokens.textContent = usage
          ? `Tokens — input: ${usage.input_tokens}, output: ${usage.output_tokens}`
          : "Token usage unavailable";
        message.appendChild(tokens);
      }
      document.querySelector("#messages").appendChild(message);
      message.scrollIntoView({ block: "nearest" });
    }

    function renderMessages(messages) {
      const container = document.querySelector("#messages");
      container.replaceChildren();
      messages.forEach((message) => addMessage(
        message.role,
        message.content,
        message.role === "assistant" && message.input_tokens !== null
          ? { input_tokens: message.input_tokens, output_tokens: message.output_tokens }
          : null
      ));
    }

    async function openConversation(conversationId) {
      const result = await api(`/api/conversations/${conversationId}/messages`);
      currentConversationId = conversationId;
      document.querySelector("#conversation-title").textContent = result.conversation.title;
      document.querySelector("#provider").value = result.conversation.provider;
      renderMessages(result.messages);
      showPanel("chat-panel");
    }

    async function loadHistory() {
      const conversations = await api("/api/conversations");
      const list = document.querySelector("#history-list");
      list.replaceChildren();
      if (conversations.length === 0) {
        list.textContent = "No conversations yet.";
        return;
      }
      conversations.forEach((conversation) => {
        const button = document.createElement("button");
        button.className = "history-item";
        button.textContent = `${conversation.title} · ${conversation.message_count} messages · ${conversation.provider}`;
        button.addEventListener("click", () => openConversation(conversation.id));
        list.appendChild(button);
      });
    }

    async function startConversation() {
      const result = await api("/api/conversations", {
        method: "POST",
        body: JSON.stringify({ provider: document.querySelector("#provider").value })
      });
      await openConversation(result.id);
      document.querySelector("#question").focus();
    }

    async function loadAdminSummary() {
      const result = await api("/api/admin/summary");
      document.querySelector("#active-handbook").textContent =
        result.active_handbook || "No handbook selected";
      const summary = document.querySelector("#usage-summary");
      summary.replaceChildren();

      const totals = document.createElement("div");
      totals.className = "summary";
      [
        ["Assistant replies", result.usage.totals.assistant_messages],
        ["Metered replies", result.usage.totals.metered_messages],
        ["Input tokens", result.usage.totals.input_tokens],
        ["Output tokens", result.usage.totals.output_tokens]
      ].forEach(([label, value]) => {
        const metric = document.createElement("div");
        metric.className = "metric";
        metric.append(document.createTextNode(label));
        const strong = document.createElement("strong");
        strong.textContent = Number(value).toLocaleString();
        metric.appendChild(strong);
        totals.appendChild(metric);
      });
      summary.appendChild(totals);

      const table = document.createElement("table");
      const head = document.createElement("tr");
      ["Provider", "Replies", "Input tokens", "Output tokens"].forEach((label) => {
        const cell = document.createElement("th");
        cell.textContent = label;
        head.appendChild(cell);
      });
      const thead = document.createElement("thead");
      thead.appendChild(head);
      table.appendChild(thead);
      const tbody = document.createElement("tbody");
      result.usage.providers.forEach((item) => {
        const row = document.createElement("tr");
        [item.provider, item.assistant_messages, item.input_tokens, item.output_tokens].forEach((value) => {
          const cell = document.createElement("td");
          cell.textContent = String(value);
          row.appendChild(cell);
        });
        tbody.appendChild(row);
      });
      table.appendChild(tbody);
      summary.appendChild(table);
    }

    let chromaOffset = 0;
    async function loadChromaRecords(offset = 0) {
      const status = document.querySelector("#chroma-status");
      status.classList.remove("error");
      status.textContent = "Loading stored chunks...";
      const result = await api(`/api/admin/chroma?offset=${offset}&limit=20`);
      chromaOffset = result.offset;
      document.querySelector("#chroma-summary").textContent =
        `${result.count.toLocaleString()} chunks · ${result.collection}`;
      const container = document.querySelector("#chroma-records");
      container.replaceChildren();
      if (result.records.length === 0) {
        container.textContent = "No chunks on this page.";
      } else {
        const table = document.createElement("table");
        const head = document.createElement("tr");
        ["ID", "Metadata", "Document chunk"].forEach((label) => {
          const cell = document.createElement("th");
          cell.textContent = label;
          head.appendChild(cell);
        });
        const thead = document.createElement("thead");
        thead.appendChild(head);
        table.appendChild(thead);
        const tbody = document.createElement("tbody");
        result.records.forEach((record) => {
          const row = document.createElement("tr");
          [record.id, JSON.stringify(record.metadata), record.document].forEach((value) => {
            const cell = document.createElement("td");
            cell.textContent = value;
            row.appendChild(cell);
          });
          tbody.appendChild(row);
        });
        table.appendChild(tbody);
        container.appendChild(table);
      }
      document.querySelector("#chroma-previous").disabled = chromaOffset === 0;
      document.querySelector("#chroma-next").disabled =
        chromaOffset + result.records.length >= result.count;
      status.textContent = `Showing ${result.records.length} chunks starting at ${chromaOffset}.`;
    }

    document.querySelectorAll(".tab").forEach((tab) => {
      tab.addEventListener("click", () => showPanel(tab.dataset.panel));
    });

    document.querySelector("#new-conversation").addEventListener("click", async () => {
      try { await startConversation(); }
      catch (error) { document.querySelector("#chat-status").textContent = error.message; }
    });

    document.querySelector("#chat-form").addEventListener("submit", async (event) => {
      event.preventDefault();
      const textarea = document.querySelector("#question");
      const message = textarea.value.trim();
      if (!message) return;
      if (!currentConversationId) await startConversation();
      textarea.value = "";
      document.querySelector("#chat-status").textContent = "";
      addMessage("user", message);
      try {
        const result = await api(`/api/conversations/${currentConversationId}/messages`, {
          method: "POST",
          body: JSON.stringify({ message, provider: document.querySelector("#provider").value })
        });
        addMessage("assistant", result.answer, result.usage);
        document.querySelector("#conversation-title").textContent = result.title;
        await loadHistory();
      } catch (error) {
        document.querySelector("#chat-status").textContent = error.message;
        document.querySelector("#chat-status").classList.add("error");
      }
    });

    document.querySelector("#upload-form").addEventListener("submit", async (event) => {
      event.preventDefault();
      const file = document.querySelector("#handbook-file").files[0];
      if (!file) return;
      const status = document.querySelector("#upload-status");
      status.classList.remove("error");
      status.textContent = "Uploading PDF and rebuilding the in-memory index...";
      try {
        const body = new FormData();
        body.append("file", file);
        const result = await api("/api/admin/upload", { method: "POST", body });
        status.textContent = `Index refreshed. Active handbook: ${result.active_handbook}`;
        document.querySelector("#handbook-file").value = "";
        await loadAdminSummary();
        await loadChromaRecords();
      } catch (error) {
        status.textContent = error.message;
        status.classList.add("error");
      }
    });

    document.querySelector("#refresh-chroma").addEventListener("click", () => {
      loadChromaRecords().catch((error) => {
        const status = document.querySelector("#chroma-status");
        status.textContent = error.message;
        status.classList.add("error");
      });
    });

    document.querySelector("#chroma-previous").addEventListener("click", () => {
      loadChromaRecords(Math.max(0, chromaOffset - 20)).catch((error) => {
        const status = document.querySelector("#chroma-status");
        status.textContent = error.message;
        status.classList.add("error");
      });
    });

    document.querySelector("#chroma-next").addEventListener("click", () => {
      loadChromaRecords(chromaOffset + 20).catch((error) => {
        const status = document.querySelector("#chroma-status");
        status.textContent = error.message;
        status.classList.add("error");
      });
    });

    document.querySelector("#logout").addEventListener("click", async () => {
      try { await api("/api/logout", { method: "POST" }); }
      finally { window.location.assign("/login"); }
    });

    async function initialize() {
      const session = await api("/api/session");
      csrfToken = session.csrf_token;
      currentUser = session.user;
      if (!currentUser) {
        window.location.replace("/login");
        return;
      }
      document.querySelector("#identity").textContent =
        `${currentUser.username} (${currentUser.role})`;
      if (currentUser.role === "admin") {
        document.querySelector("#admin-tab").hidden = false;
      }
      const conversations = await api("/api/conversations");
      if (conversations.length) await openConversation(conversations[0].id);
      else await startConversation();
    }
    initialize().catch((error) => {
      document.querySelector("#chat-status").textContent = error.message;
    });
