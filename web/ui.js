const $ = id => document.getElementById(id);
const form = document.querySelector("form");
const dialog = document.querySelector("dialog");
const names = {hybrid: "Kết hợp", bm25: "BM25", dense: "BGE-M3"};
let files = [];

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function link(doc, label) {
  const a = element("a", label);
  a.href = "/pdf/" + encodeURIComponent(doc.file_id) + "#page=" + (doc.page || 1);
  a.target = "_blank";
  a.rel = "noopener";
  return a;
}

function fold(s) {
  return s.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "").replaceAll("đ", "d");
}

function filterLibrary() {
  const matches = files.filter(d => fold(d.title).includes(fold($("filter").value.trim())));
  $("files").replaceChildren(...matches.map(d => link(d, d.title + " · " + d.pages + " trang")));
  if (!matches.length) $("files").textContent = "Không có tài liệu phù hợp.";
}

fetch("/api/library").then(response => response.json()).then(data => {
  files = data.sort((a,b) => a.title.localeCompare(b.title, "vi"));
  $("count").textContent = files.length;
  filterLibrary();
}).catch(() => $("files").textContent = "Không tải được thư viện.");
$("filter").oninput = filterLibrary;
$("library").onclick = () => dialog.showModal();
$("close").onclick = () => dialog.close();

function render(data) {
  $("status").textContent = data.notes.join(" ");
  $("meta").textContent = names[data.mode] + " · " + data.seconds + " giây";
  $("answer").replaceChildren();
  for (const token of (data.answer || "").split(/(\[\d+\])/)) {
    const hit = data.hits[Number(token.slice(1,-1)) - 1];
    $("answer").append(/^\[\d+\]$/.test(token) && hit ? link(hit, token) : token);
  }
  $("sources").replaceChildren();
  data.hits.forEach((doc, i) => {
    const entry = document.createElement("details");
    const summary = "[" + (i + 1) + "] " + doc.title + " · Trang " + doc.page;
    const body = document.createElement("div");
    body.append(element("p", doc.text), link(doc, "Mở trang " + doc.page + " trong PDF ↗"));
    entry.append(element("summary", summary), body);
    entry.open = i === 0;
    $("sources").append(entry);
  });
  $("results").hidden = false;
}

form.onsubmit = async event => {
  event.preventDefault();
  if ($("submit").disabled) return;
  const question = $("query").value.trim();
  if (question.length < 2) {
    $("status").textContent = "Hãy nhập câu hỏi trước khi tra cứu.";
    return;
  }
  const body = JSON.stringify({question, mode:$("mode").value, generate:$("generate").checked});
  document.body.classList.add("active");
  $("examples").hidden = $("results").hidden = true;
  for (const input of form.elements) input.disabled = true;
  $("status").textContent = "Đang tra cứu… Lần đầu có thể mất một phút để nạp mô hình.";
  try {
    const response = await fetch("/api/ask", {
      method:"POST", headers:{"Content-Type":"application/json"}, body
    });
    if (!response.ok) throw new Error(response.status);
    render(await response.json());
  } catch (error) {
    $("examples").hidden = false;
    $("status").textContent = error.message === "422" ? "Hãy nhập câu hỏi có nội dung." :
      "Tra cứu thất bại. Hãy thử lại với BM25 và tắt trả lời bằng AI.";
  } finally {
    for (const input of form.elements) input.disabled = false;
  }
};
$("query").onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
};
for (const button of document.querySelectorAll(".grid button")) {
  button.onclick = () => {
    $("query").value = button.lastChild.textContent;
    form.requestSubmit();
  };
}
$("clear").onclick = () => {
  $("query").value = $("status").textContent = "";
  $("results").hidden = true;
  $("examples").hidden = false;
  document.body.classList.remove("active");
  $("query").focus();
};
