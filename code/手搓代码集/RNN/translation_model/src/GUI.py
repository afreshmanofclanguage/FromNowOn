"""本地 Flask 翻译页。"""

from flask import Flask, render_template_string, request


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>中英翻译</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; background: #f2f5f4; color: #172925;
           font: 16px/1.6 "Inter", "Microsoft YaHei", sans-serif; }
    main { max-width: 72rem; padding: clamp(1rem, 5vw, 4rem); margin: auto; }
    h1 { font-size: clamp(2rem, 4vw, 3rem); margin: 0 0 1.5rem; }
    .panels { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
    section { padding: 1.25rem; background: white; border: 1px solid #cfdbd7; border-radius: 12px; }
    label, h2 { display: block; font-size: 1rem; font-weight: 700; margin: 0 0 .75rem; }
    textarea, output { display: block; font: inherit; width: 100%; min-height: 8rem; }
    textarea { padding: .75rem; border: 1px solid #a5b8b0; border-radius: 6px; resize: vertical; }
    output { overflow-wrap: anywhere; }
    button { margin-top: 1rem; padding: .6rem 1.5rem; border: 0; border-radius: 6px;
             background: #1b5b4a; color: white; font: inherit; cursor: pointer; }
    .error { color: #9b2f2f; }
    @media (max-width: 650px) { .panels { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main>
    <h1>中英翻译</h1>
    <form method="post">
      <div class="panels">
        <section>
          <label for="source">中文</label>
          <textarea id="source" name="sentence" placeholder="输入一句中文短句" required>{{ sentence }}</textarea>
        </section>
        <section>
          <h2 id="translation-title">英文</h2>
          <output aria-labelledby="translation-title">{{ translation }}</output>
        </section>
      </div>
      {% if error %}<p class="error" role="alert">{{ error }}</p>{% endif %}
      <button type="submit">翻译</button>
    </form>
  </main>
</body>
</html>"""


class GUI:
    def __init__(self, translate):
        self.app = Flask(__name__)
        self.app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

        @self.app.route("/", methods=["GET", "POST"])
        def index():
            sentence, translation, error = "", "", ""
            if request.method == "POST":
                sentence = request.form.get("sentence", "")
                try:
                    translation = translate(sentence)
                    if not translation:
                        error = "模型没有生成译文，请试试另一条短句。"
                except ValueError as exc:
                    error = str(exc)
            return render_template_string(
                PAGE, sentence=sentence, translation=translation, error=error
            )

    def run(self, port):
        self.app.run(host="127.0.0.1", port=port)
