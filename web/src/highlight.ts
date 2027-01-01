export type Token = [className: string, text: string];
export type Language = "xenos" | "wgsl" | "glsl" | "hlsl";

const XENOS =
  /(;.*|\/\/.*)|(\^[0-9A-F:]+)|(\b(?:xps_3_0|xvs_3_0|defi?|defb|serialize)\b)|(\((?:!)?p0\)|!?\bb\d+\b|\bi\d+\b|\bL_?\w+\b)|(\b(?:r\d+|r(?=\[)|aL|a0)\b)|(\b(?:c\d+|c(?=\[)|tf\d+|vf\d+)\b)|(\b(?:o[CD]\w+|oPos|oPts|o\d+|eA|eM\d|export\d+)\b)|(\b\w+(?==))|(-?\b(?:0x[0-9A-Fa-f]+|\d+(?:\.\d+)?(?:e-?\d+)?)\b)/g;
const XENOS_CLASSES = ["comment", "raw", "keyword", "flow", "reg", "const", "export", "attr", "number"];

const CODE =
  /(\/\/.*)|(^#.*|@\w+|\[\w+\])|(\b(?:fn|let|var|const|return|if|else|for|while|loop|switch|case|default|break|continue|discard|struct|layout|in|out|uniform|buffer|precision|highp|static|cbuffer|register|diagnostic|inout|true|false)\b)|(\b(?:[iub]?vec[234][fiu]?|(?:float|int|uint|bool)[234]?|f32|i32|u32|void|array|sampler\w*|[iu]?texture_\w+|Texture\w+|SamplerState)\b)|(\b(?:r\d+|a0|aL|p0|ps)\b|\br(?=\[))|(\bc\d*\b|\btf\d+\w*\b|\bvf\d+\w*\b)|(\b(?:oC\d|oPos|oPts|oDepth|o\d+)\b)|(\b[A-Za-z_]\w*(?=\())|(\b\d+(?:\.\d+)?(?:e[-+]?\d+)?[uf]?\b)/g;
const CODE_CLASSES = ["comment", "attr", "keyword", "type", "reg", "const", "export", "call", "number"];

/** Splits one line into coloured pieces; joined together they are the line again. */
export function tokenize(line: string, language: Language): Token[] {
  const [pattern, classes] = language === "xenos" ? [XENOS, XENOS_CLASSES] : [CODE, CODE_CLASSES];
  const out: Token[] = [];
  let at = 0;
  for (const match of line.matchAll(pattern)) {
    if (match.index > at) out.push(["", line.slice(at, match.index)]);
    const group = match.slice(1).findIndex((g) => g !== undefined);
    out.push([classes[group] ?? "", match[0]]);
    at = match.index + match[0].length;
  }
  if (at < line.length) out.push(["", line.slice(at)]);
  return out;
}

/** Appends a line as coloured spans. Text never goes through an HTML parser. */
export function paint(parent: HTMLElement, line: string, language: Language): void {
  for (const [name, text] of tokenize(line, language)) {
    if (!name) {
      parent.append(text);
      continue;
    }
    const span = document.createElement("span");
    span.className = `t-${name}`;
    span.textContent = text;
    parent.append(span);
  }
}
