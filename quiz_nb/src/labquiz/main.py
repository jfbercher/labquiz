import sys

IS_JUPYTERLITE = "pyodide" in sys.modules or "piplite" in sys.modules
IS_MYSTRAL = hasattr(sys, '_mystral_env')

if IS_MYSTRAL:
    from . import mystral_widgets as widgets
    from .mystral_widgets import display, Markdown, Javascript
    def update_display(*args, **kwargs): pass
else:
    import ipywidgets as widgets
    from IPython.display import display, update_display, Markdown, Javascript
import yaml, random, datetime, requests, json
import threading, time, io
from io import BytesIO
from cryptography.fernet import Fernet
import asyncio
import random
import numpy as np
import pandas as pd
from pathlib import Path
from .utils import get_full_object_hash
from .i18n import _
from .convert_utils import to_html, evaluate_fstring


from cryptography.fernet import Fernet as Qwsp
Qwsp.weight = Qwsp.decrypt

rng = np.random.default_rng()

# Patch for request so as not to block during logs
# Synchronous request --> passes on a thread


def patch_requests_post(callback=None):
    """
 Replaces requests.post with a threaded version (classic Jupyter only). 
 The callback (optional) receives the response as an argument.
    """
    if IS_JUPYTERLITE:
        print("JupyterLite detected: Patch thread ignored (not supported).")
        return

    _original_post = requests.post

    def threaded_post(*args, **kwargs):
        def worker():
            try:
                response = _original_post(*args, **kwargs)
                if callback:
                    callback(response)
            except Exception as e:
                if callback:
                    callback(e)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        return None # The function immediately returns control to the Kernel

    requests.post = threaded_post
    #print("Patch requests.post applied (Mode Threaded).")

_MYSTRAL_STYLE_ROOT = None


def _get_mystral_style_root():
    """Where a <style> has to live to reach what this cell draws.

    Everything the quiz renders goes into ``__mystral_cell_output``, and in
    Mystral that node sits inside the editor's shadow root -- the editor is
    mounted in one per tab, on a ``div.myst-tab-container``.  A style appended
    to ``document.head`` does not cross that boundary, so the checkbox, table
    and MCQ rules were loaded and applied to nothing.

    The root is asked of the node itself rather than assumed, because the
    editor mounts one shadow root per tab: the cell's own output names the
    tab it belongs to, where a lookup by class would always name the first
    one and leave a second open document unstyled.

    It is remembered once found, because the editor clears
    ``__mystral_cell_output`` as soon as the cell finishes: a style added later
    -- from a callback, or a second `ensure_style` -- would otherwise land in
    the document and vanish from view.  The tab container is the last resort,
    for a first call made outside a cell run.
    """
    global _MYSTRAL_STYLE_ROOT
    import js as _js

    out = getattr(_js.globalThis, "__mystral_cell_output", None)
    if out is not None:
        root = out.getRootNode()
        if root.nodeType == 11:
            _MYSTRAL_STYLE_ROOT = root
            return root
        return _js.document.head

    if _MYSTRAL_STYLE_ROOT is not None:
        return _MYSTRAL_STYLE_ROOT

    host = _js.document.querySelector(".myst-tab-container")
    if host is not None and host.shadowRoot is not None:
        _MYSTRAL_STYLE_ROOT = host.shadowRoot
        return _MYSTRAL_STYLE_ROOT

    return _js.document.head


def _find_style(root, style_id):
    """`getElementById` is the document's; a shadow root answers a selector."""
    return root.querySelector("#" + style_id)


def remove_style(style_id="custom-checkbox"):
    if IS_MYSTRAL:
        el = _find_style(_get_mystral_style_root(), style_id)
        if el:
            el.remove()
    else:
        from IPython.display import Javascript, display
        return Javascript(f"""
        var s = document.getElementById("{style_id}");
        if (s) {{ s.remove(); }}
        """)

def ensure_style(css: str, style_id="custom-style"):
    if IS_MYSTRAL:
        import js as _js
        root = _get_mystral_style_root()
        old = _find_style(root, style_id)
        if old:
            old.remove()
        s = _js.document.createElement("style")
        s.id = style_id
        s.textContent = css
        root.appendChild(s)
    else:
        from IPython.display import HTML, display
        display(HTML(f"""
        <script>
         var s = document.getElementById("{style_id}");
         if (s) {{ s.remove(); }}
         if (!document.getElementById("{style_id}")){{
            const style = document.createElement("style");
            style.id = "{style_id}";
            style.innerHTML = `{css}`;
            document.head.appendChild(style);
        }}
        </script>
        """))

def inject_style(css_code: str, style_id="custom-style"):
    if IS_MYSTRAL:  # Pyodide pur
        import js as _js
        root = _get_mystral_style_root()
        if not _find_style(root, style_id):
            style = _js.document.createElement("style")
            style.id = style_id
            style.textContent = css_code
            root.appendChild(style)
    else:  # Jupyter classique
        from IPython.display import HTML, display

        display(HTML(f'<style id="{style_id}">{css_code}</style>'))


def inject_script(js_code: str, script_id="custom-script"):
    if IS_MYSTRAL:  # Pyodide pur
        import js as _js

        if not _js.document.getElementById(script_id):
            script = _js.document.createElement("script")
            script.id = script_id
            script.textContent = js_code
            _js.document.head.appendChild(script)
    else:  # Jupyter classique
        from IPython.display import HTML, display

        display(HTML(f'<script id="{script_id}">{js_code}</script>'))
    
def internetOk(URL): 
    print("Testing internet connexion...", end=' ')
    try:
        r = requests.get(URL, params={"key": "IOK33"})
        if r.status_code == 200:
            print("Connexion ok")
            return json.loads(r.content)['value']
        else:
            print(r.status_code) 
            if r.status_code == 404: 
                print("Bad URL")
            else:
                print("Connexion issue")
            return False
    except:
        print("No internet connexion")
        return False
def strip_f_prefix(template: str) -> str:
    import re
    return re.sub(r'^\s*f([\'"]{1,3})', r'\1', template, count=1)

def replace_latex_braces(template):
    import re
    def process_math(match):
        content = match.group(1)

        content = re.sub(
            r'\\[a-zA-Z]+\{[^{}]*\}',
            lambda m: m.group(0).replace('{', '{{').replace('}', '}}'),
            content
        )

        return f"${content}$"

    return re.sub(
        r'(?<!\\)\$(.+?)(?<!\\)\$',
        process_math,
        template,
        flags=re.DOTALL
    )

def evaluate_fstring_prev(template, context):
    import re
    if not isinstance(template, str): return template
    template = strip_f_prefix(template)
    
    # Replace $.{...}..$ with {{...}} for latex commands but not for possible "f-strings"
    template = re.sub(
    r'(?<!\\)\$(.+?)(?<!\\)\$',
    lambda m: '$' + re.sub(
        r'\\[a-zA-Z]+\{[^{}]*\}',
        lambda c: c.group(0).replace('{', '{{').replace('}', '}}'),
        m.group(1)
    ) + '$',
    template,
    flags=re.DOTALL
    )
    

    safe_globals = {
        "__builtins__": {},
        "np": np,
    }

    val = eval("f" + repr(template), safe_globals, context).strip("'").strip('"')
    return val
    
def safe_eval(expr):
    """
    Evaluate expression in a restricted namespace.
    Only rng, numpy and pandas are allowed.
    """
    return eval(expr, {"__builtins__": {}}, {"rng": rng, "np": np, "pd": pd})

def smart_fmt(x):
    return f"{x:.2f}".rstrip("0").rstrip(".")

class QuizLab:
    
    if IS_MYSTRAL:
        from . import mystral_widgets as widgets
        from .mystral_widgets import display, Javascript, Markdown
    else:
        import ipywidgets as widgets
        from IPython.display import display, Javascript, Markdown
    from .utils import decode_dict_base64, calculate_quiz_score
    from .utils import get_full_object_hash
    
    _instance = None
    _registry = {}
    #_CHECKALIVE = 60

    
    def __init__(self,  URL="", QUIZFILE="", 
                 needAuthentification=True, googleAuthentification=False, mandatoryInternet=False, 
                 retries=2, exam_mode=False, test_mode=False, tips_penalty=None, 
                 groups=[],
                 CHECKALIVE=600, INACTIVITY_TIMEOUT=3600,
                 in_streamlit=False,
                 silentStart=False):
        from .utils import StudentForm,  check_installed_package_integrity
        
        QUIZFILE_ORI = QUIZFILE
        self.in_streamlit = in_streamlit
        default_grading_dict = { # Given answer, Expected answer
            (True, True): 1.0, # True positive: Checked and the correct answer was true
            (True, False): -1.0, # False positive: Checked when the correct answer was false
            (False, True): 0.0, # False negative: Did not check though the correct answer was true
            (False, False): 0.0 # True negative: Did not check and the correct answer was indeed false
        }
        
        tic = time.perf_counter()
        #self.stop_event = threading.Event()
        if not self.in_streamlit:
            self.stop_event = asyncio.Event() # Remplace threading.Event
            self.stop_check_event = asyncio.Event() 
        self.quiz_bank = {}
        self.exam_mode = exam_mode
        self.test_mode = test_mode
        self.quiz_results = {}
        self.quiz_counts = {}
        self.quiz_correct = {}
        self.score_global = 0.0
        self.user_answers = {}
        self.keep_alive = True
        self.student = StudentForm(groups=groups)
        self.student.name = ""
        self.needAuthentification = needAuthentification
        self.googleAuthentification = googleAuthentification
        self.domains = None
        self.groups = groups
        self.encoded = False
        self.encrypted = False
        self.retries = retries
        self.sheetTransfer = True
        self.SHEET_URL = URL
        self.QUIZFILE = QUIZFILE if isinstance(QUIZFILE, str) else QUIZFILE.name
        self._CHECKALIVE = CHECKALIVE
        self.current_quiz_id = ""
        self.weights = default_grading_dict
        #self.question = ""
        self.machine_id = ""
        self.internetOK = ''
        self.last_activity = time.monotonic()
        self.inactivity_timeout = INACTIVITY_TIMEOUT
        self._timeout_logged = False
        self.nb_tips = 2
        self.tips_penalty = 0.5 if tips_penalty is None else tips_penalty
        
        self.style = widgets.HTML( 
            "<style>"
            ".correct { color:#008000; font-weight:bold; margin:4px 0; }"
            ".wrong { color:#b30000; font-weight:bold; margin:4px 0; }"
            ".tip { margin-left:20px; color:#444; font-style:italic }"
            "</style>"
        )
        
        #self.thread = threading.Thread(target=self.check_alive, daemon=True)
        patch_requests_post()
        
        self.internetOK = internetOk(URL) if mandatoryInternet else ''
        if mandatoryInternet and not self.internetOK:
            raise Exception(_("No internet connexion or bad URL"))
        
        
        self.init()
        ensure_style(self.checkbox_style, style_id="custom-checkbox")
        ensure_style(self.tables_style, style_id="custom-tables")
        ensure_style(self.mcq_style, style_id="custom-mcq-style")
        #inject_script(self.mcq_script, script_id="custom-mcq-script")


        check_installed_package_integrity(silentStart=silentStart)
        
        if not QUIZFILE_ORI=="": 
            tic = time.perf_counter()
            self.load_from_yaml(QUIZFILE_ORI)
            toc = time.perf_counter()
            #print(f"Temps d'exécution load : {toc-tic:.3f} seconde(s)")
        
        # Ceci permet de ne créer qu'une seule instance logique 
        # (un seul thread de surveillance en réalité) pour un QUIZFILE donné
        # il peut y avoir plusieurs instances pour le même QUIZFILE, mais un seul thread
        # si autre QUIZFILE, autre thread de surveillance. 

        # This allows us to create only one logical instance 
        # (only one monitoring thread in reality) for a given QUIZFILE
        # there can be multiple instances for the same QUIZFILE, but only one thread
        # if other QUIZFILE, other monitoring thread.
        if QUIZFILE in QuizLab._registry:
            old = QuizLab._registry[QUIZFILE]
            old.stop() # Arrêt du thread
            # restaure les quiz déjà effectués
            self.retries = old.retries
            self.quiz_results = old.quiz_results
            self.quiz_counts = old.quiz_counts
            self.quiz_correct = old.quiz_correct
        
            
        QuizLab._registry[QUIZFILE] = self  
        
        if not self.in_streamlit:
            self.stop_event = asyncio.Event() # Replace threading.Event
        self._task = None
        self._check_task = None
        self.start()
        toc = time.perf_counter()
        #print(f"Temps d'exécution __init__ : {toc-tic:.3f} seconde(s)")
    
    def hash(self):
        return get_full_object_hash(self, modules = ['main', 'utils'],
                             WATCHLIST=['exam_mode', 'test_mode', 'retries', 'tips_penalty'])

        
    def testInternet(self):
        self.internetOK = internetOk(self.SHEET_URL) #
        if mandatoryInternet and not self.internetOK:
            raise Exception(_("No internet connexion or bad URL"))
    
    def start(self):
        """Launches monitoring without blocking the main thread"""
        # Dans JupyterLite/IPython, la boucle tourne déjà.
        # On crée une tâche non-bloquante.
        # In JupyterLite/IPython, the loop is already running. 
        # We create a non-blocking task.
        if not self.in_streamlit:
            self._task = asyncio.create_task(self.check_alive())


    def stop(self):
        if not self.in_streamlit:
            self.stop_event.set()
            if self._task:
                # Optionnel : pour forcer l'arrêt immédiat si nécessaire
                # Optional: to force an immediate stop if necessary
                # self._task.cancel() 
                print(_("--> Restarting the quiz under a new name..."))
                #print()
    def register_activity(self):
        """Shall be called on each form submission to update the last activity time."""
        self.last_activity = time.monotonic()

    def is_active_old(self):
        active = (time.monotonic() - self.last_activity) < self.inactivity_timeout
        if not active:
            print(_("Inactivity timeout... Pausing event monitoring..."))
        return active
    
    def is_active(self):
        active = (time.monotonic() - self.last_activity) < self.inactivity_timeout
        if not active:
            if not self._timeout_logged:
                print(_("Inactivity timeout... Pausing event monitoring..."))
                self._timeout_logged = True
        else:
            self._timeout_logged = False  # reset if activity restarts
        return active
    
## Styling of checkboxes and correction
    checkbox_style = """
     /* base */
        .custom.widget-checkbox_bis input[type="checkbox"] {
            appearance: none;
            -webkit-appearance: none;
            -moz-appearance: none;
            width: 12px;
            height: 12px;
            top: 2px;
            border: 2px solid gray;
            border-radius: 4px;
            position: relative;
            cursor: pointer;
            color: black;
        }

        /* coche ✓ */
        .custom.widget-checkbox_bis input[type="checkbox"]:checked::after {
            content: "✓";
            position: absolute;
            top: -9px;
            left: -0px;
            font-size: 16px;
            font-weight: bold;
            color: currentColor; 
        } 
    


.custom.widget-checkbox input[type="checkbox"] {
    appearance: none;
    -webkit-appearance: none;
    -moz-appearance: none;

    width: 14px;
    height: 15px;
    border: 2px solid gray;
    border-radius: 4px;
    position: relative;
    cursor: pointer;

    box-sizing: border-box;
    vertical-align: middle;
}

/* coche */
.custom.widget-checkbox input[type="checkbox"]:checked::after {
    content: "";
    position: absolute;

    /* centrage géométrique */
    left: 50%;
    top: 40%; /* was 50% */
    transform: translate(-50%, -50%) rotate(35deg);

    /* proportions relatives */
    /*width: 5px;
    height: 9px;*/
    width: 35%;      /* largeur = 35% de la case */
    height: 70%;     /* hauteur = 50% de la case */


    border: solid currentColor;
    border-width: 0 2px 2px 0;
}

    
    
    /* new*/
    .custom.widget-checkbox_new input[type="checkbox"] {
    appearance: none;
    width: 12px;
    height: 12px;
    border: 2px solid gray;
    border-radius: 4px;
    position: relative;
    cursor: pointer;
    box-sizing: border-box;
}

.custom.widget-checkbox_new input[type="checkbox"]:checked::after {
    content: "";
    position: absolute;
    left: 3px;
    top: 0px;
    width: 3px;
    height: 6px;
    border: solid currentColor;
    border-width: 0 2px 2px 0;
    transform: rotate(45deg);
}
/*end new*/

        /* OK */
        .match.custom.widget-checkbox input[type="checkbox"] {
            border-color: green;
        }

        .match.custom.widget-checkbox input[type="checkbox"]:checked::after {
            color: green;
        }

        /* KO */
        .mismatch.custom.widget-checkbox input[type="checkbox"] {
            border-color: red;
         }
         
        .mismatch.custom.widget-checkbox input[type="checkbox"]:checked::after {
            color: red;

        .green-bg input { background-color: #d4edda; !important;} 
        .red-bg input   { background-color: #f8d7da; !important;}
        }

        """
    
    tables_style = """
    table.styled {
        width: 60%; margin: 1em auto; border-collapse: collapse;
        table-layout: fixed;
        font: 0.9rem -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;
        border: 1px solid #e5e7eb; border-radius: 6px; overflow: hidden;
    }
    table.styled th, table.styled td {
        padding: 6px 8px; text-align: center;
    }
    table.styled thead th {
        background: #f6f8fa; border-bottom: 2px solid #d0d7de; font-weight: 600;
    }
    table.styled tbody td {
        border-bottom: 1px solid #d0d7de;
    }
    table.styled td:first-child,
    table.styled th:first-child {
        font-weight: 600;
        width: 25%; 
        border-right: 2px solid #d0d7de;            
        white-space: nowrap;
        background: #f9fafb;
    }
    """

    mcq_style ="""
    .mcq-container {
        -webkit-user-select: none;
        -moz-user-select: none;
        -ms-user-select: none;
        user-select: none;
    }

    """




    def inject_css(self, style=checkbox_style):
        # css adapté pour les checkboxes // css suitable for checkboxes
        if IS_MYSTRAL:
            import js as _js
            s = _js.document.createElement("style")
            s.textContent = style
            _get_mystral_style_root().appendChild(s)
        else:
            from IPython.display import display, HTML
            display(HTML(f"""
            <style>
            {style}
            </style>
            """))


        
    def _getParameters(self):
        from .utils import get_source_integrity_hash, get_full_object_hash
        return  {
                    "exam_mode": self.exam_mode,
                    "test_mode": self.test_mode,
                    "retries": self.retries,
                    "tips_penalty": self.tips_penalty,
                    "counts": ",".join(str(v) for k, v in sorted(self.quiz_counts.items())),
                    "corrections": ",".join(str(v) for k, v in sorted(self.quiz_correct.items())),
                     "full_hash": get_full_object_hash(self, modules = ['main', 'utils'],
                             WATCHLIST=['exam_mode', 'test_mode', 'retries', 'tips_penalty'])
                   }

        

    # -------------------------
    # Widgets for question
    # -------------------------
    def _make_question_widget(self, question):

        question_html = to_html(question)
        try:
            inner = widgets.HTMLMath(
                f"<div style='max-width:1800px; white-space: normal;'>{question_html}</div>"
            )
        except Exception:
            print("une exception dans le make_question_widget")            
            inner = widgets.HTML(
                f"<div style='max-width:1800px; white-space: normal;'>{question_html}</div>"
            )

        wrapper = widgets.HBox([inner])
        wrapper.layout = widgets.Layout(padding="0px", margin="0px", align_items="flex-start")
        inner.layout = widgets.Layout(padding="0px", margin="0px")
        return wrapper

    # -------------------------
    # Fabrique de widgets
    # -------------------------
    def build_answer_widgets(self, question, quiz_type, propositions):
        rows, widgets_list = [], []

        if quiz_type == "mcq":
            for prop in propositions:
                '''
                cb = widgets.Checkbox(value=False, style={'description_width': '20%'})
                cb.add_class("custom") 
                cb.layout = widgets.Layout(margin="0px", padding="0px")

                lbl = self._make_question_widget(prop["proposition"])
                lbl.layout = widgets.Layout(width="70%", margin="5px 0 0 -15%")

                row = widgets.HBox([cb, lbl])
                row.layout = widgets.Layout(align_items='flex-start', margin='4px 0', padding="0px")

                rows.append(row)
                widgets_list.append(cb)'''

                # Checkbox : on lui donne une largeur fixe (ou flex-basis) 
                # pour éviter qu'elle ne bouge
                cb = widgets.Checkbox(value=False, indent=False) # indent=False aide aussi
                cb.add_class("custom") 
                cb.layout = widgets.Layout(
                    width='auto', 
                    flex='0 0 35px',      # Fixed width for the checkbox area
                    margin='0px 0 0 30px'   # Margin: Top 0, Right 0, Bottom 0, Left 30px
                )
                

                # Label : on retire la marge négative et on utilise flex-grow
                lbl = self._make_question_widget(prop["proposition"])
                lbl.layout = widgets.Layout(
                    flex='1 1 auto',  # Prend tout l'espace restant
                    width='auto',     # On laisse flexbox gérer la largeur
                    margin='0px'      # Plus besoin de bidouiller les marges
                )

                row = widgets.HBox([cb, lbl])
                row.layout = widgets.Layout(
                    #align_items='center', # Aligne verticalement au centre (mieux pour les checkbox)
                    # Sous Mystral, la case est un conteneur flex qui ne
                    # contient aucun texte : il n'a donc pas de ligne de base a
                    # lui, et le navigateur en fabrique une a partir de son bord
                    # inferieur. 'baseline' posait alors le bas de la case sur la
                    # ligne de base du texte, soit ~3px trop haut. Son wrapper
                    # faisant exactement une ligne de haut, 'flex-start' fait
                    # coincider les deux boites.
                    #
                    # Sous ipywidgets la case a sa propre structure et 'baseline'
                    # aligne correctement : on n'y touche pas.
                    align_items='flex-start' if IS_MYSTRAL else 'baseline',
                    width='100%'
                )

                feedback =  widgets.HTMLMath()
                feedback.layout =  widgets.Layout(
                    width='auto', 
                    margin='0px 0 0 30px'   # Margin: Top 0, Right 0, Bottom 0, Left 30px
                )
                row = widgets.VBox([row, feedback])

                rows.append(row)
                widgets_list.append(cb)


        elif quiz_type == "numeric":
            def tolerance_text(prop):
                parts = []
                tol_pct = prop.get("tolerance", 0)      # tolérance relative
                tol_abs = prop.get("tolerance_abs", 0)  # tolérance absolue
                if tol_pct:
                    parts.append(f" ±{tol_pct*100}%")
                if tol_abs:
                    parts.append(f" ±{tol_abs}")

                tol_texte = _("Tolerance: maximum of")+f"{_(' or ').join(parts)}" if parts else ""
                return tol_texte

            for prop in propositions:
                tol_texte = tolerance_text(prop)
                feedback =  widgets.HTMLMath()
                feedback.layout =  widgets.Layout(
                    width='auto', 
                    margin='0px 0 0 20px'   # Margin: Top 0, Right 0, Bottom 0, Left 30px
                )
                wprop = widgets.HTMLMath(f"<div style='margin-bottom:4px'>{prop['proposition']}</div>")
                if prop.get("type") == "int":
                    w_in = widgets.IntText(layout=widgets.Layout(width="200px", margin="0 0 0 20px"))
                else:
                    w_in = widgets.FloatText(layout=widgets.Layout(width="200px", margin="0 0 0 20px"))


                w = widgets.VBox([ 
                    wprop,  w_in,
                ])
                row = widgets.HBox((w, widgets.HTML(tol_texte, 
                                                    layout=widgets.Layout(margin='0 0 0 20px') )))
                row = widgets.VBox([row, feedback])

                rows.append(row)
                widgets_list.append(w_in)

        return rows, widgets_list, question
    
    def compute_score(self, propositions, user_answers, quiz_type, constraints=None, weights=None): 

        from .utils import calculate_quiz_score

        score, total_possible = calculate_quiz_score(quiz_type, user_answers, 
                                propositions, constraints=constraints, weights=weights)
        return score, total_possible

    def show(self, quiz_id, noscore=False, autovars=False, **context):
        from .utils import sanitize_dict
        """Displays a quiz (MCQ or numerical) with independent widgets"""
        from .utils import decode_dict_base64
        TYPE_MAP = {
        int: int,
        'int': int,
        bool: lambda s: s.lower() == "true" if isinstance(s, str) else s,
        'bool': lambda s: s.lower() == "true" if isinstance(s, str) else s,
        float: float,
        'float': float,
                    }
        # -------------------------
        # Sécurité & authentification
        # -------------------------
        
        if quiz_id not in self.quiz_bank:
            raise KeyError(f"Quiz '{quiz_id}' not found in bank.")
        
        if self.needAuthentification or self.googleAuthentification:
            if self.student is None or not self.student.name:
                print(_("⚠️ Authentication not carried out -- Enter your first and last name!\nThen re-execute the cell"))
                print(_("👉 Please instanciate the quiz again and/or complete the authentication"))
                #if self.googleAuthentification:
                #    await self.googleAuthentify()
                #else:
                #    self.simpleAuthentification()
                return

        if self.quiz_counts[quiz_id] >= self.retries + 1:
            print(_("😔 Maximum number of attempts already reached!!"))
            return

        if self.quiz_correct[quiz_id] == 1:
            print(_("😔 Correction already obtained for this quiz!!"))
            return
        
        # -------------------------
        # Chargement du quiz 
        # -------------------------
        def _get_protected_data():
            """Retrieves and decrypts data with error handling."""
            import copy, os
            #print(f"{quiz_id=}")
            try:
                entry = self.quiz_bank[quiz_id]
                
                if self.encrypted:  #non encoded or encoded
                    from .utils import prep
                    from cryptography.fernet import Fernet, InvalidToken
                    try:
                        h = prep(4, quiz_id, os.path.splitext(os.path.basename(self.QUIZFILE))[0], self.internetOK)
                        decrypted_data = Qwsp(h).weight(entry).decode('utf-8')
                        entry = json.loads(decrypted_data)
                    except (InvalidToken, ValueError) as e:
                        print(_("❌ Decryption error for quiz '{quiz_id}'.").format(quiz_id=quiz_id)  )
                        print(_("Check the access key or data integrity."))
                        return None, None, None, None, None
                
                question = entry.get("question", quiz_id)
                quiz_type = entry.get("type", "mcq")
                propositions = entry.get("propositions", {}) or {}
                constraints = entry.get("constraints", {}) or {}
                variables = entry.get("variables", {}) or {}

                if self.encoded:
                    propositions = decode_dict_base64(propositions)
                
                # Precaution - Change of key name in new YAML structure. Check and rename if old version
                for prop in propositions: 
                    #print("prop=", prop) 
                    if "reponse" in prop:
                        prop["answer"] = prop.pop("reponse")
                # Rename 'indices' key to 'indexes' in constraints
                for constraint in constraints:
                    if "indices" in constraint:
                        constraint["indexes"] = constraint.pop("indices")
                if quiz_type == "qcm": quiz_type = "mcq"
                if quiz_type == "qcm-template": quiz_type = "mcq-template"
                
                return copy.deepcopy(
                    (
                    question, 
                    quiz_type, 
                    propositions, 
                    constraints, 
                    variables
                    )
                )
            
            except Exception as e:
                print("_(⚠️ An unexpected error occurred during loading:)", e)
                return None, None, None, None, None
            
        
        # plus nécessaire
        def get_quiz(entry, encoded=False, encrypted=False):
            """."""

            if not encrypted: #non encoded or encoded
                question = entry.get("question", quiz_id)
                quiz_type = entry.get("type", "mcq")
                propositions = entry.get("propositions", {}) or {}
                constraints = entry.get("constraints", {}) or {}

            if encoded:
                propositions = decode_dict_base64(propositions)

            if encrypted:
                # ---------------
                from .utils import prep
                h = prep(4, quiz_id)
                from cryptography.fernet import Fernet, InvalidToken
                frt = Fernet(h)
                entry = json.loads(frt.decrypt(entry).decode('utf-8')) 
                question = entry.get("question", quiz_id)
                quiz_type = entry.get("type", "mcq")
                propositions = entry.get("propositions", []) or []
                constraints = entry.get("constraints", []) or []
                # ---------------

            # Precaution - Change of key name in new YAML structure. Check and rename if old version
            for prop in propositions: 
                if "reponse" in prop:
                    prop["answer"] = prop.pop("reponse")
            # Rename 'indices' key to 'indexes' in constraints
            for constraint in constraints:
                if "indices" in constraint:
                    constraint["indexes"] = constraint.pop("indices")
            if quiz_type == "qcm":
                quiz_type = "mcq"
            if quiz_type == "qcm-template":
                quiz_type = "mcq-template"

            return question, quiz_type, propositions, constraints 


        entry = self.quiz_bank[quiz_id]
        question, quiz_type, propositions, constraints, variables = None, None, None, None, None
        question, quiz_type, propositions, constraints, variables = _get_protected_data()
        #print(question, quiz_type, propositions, constraints)

        allContainExpected = all( 'expected' in p for p in propositions )
        
        if quiz_type in ['numeric-template', 'mcq-template']:
            #import numpy as np #  needed for eval below
            #import pandas as pd # needed for eval below
            if autovars:
                #variables = q_content.get('variables', [])
                for var_name in variables.keys():
                    engine = variables[var_name].get('engine')
                    engine_call = variables[var_name].get('call')
                    engine_prefix = "rng." if engine == "numpy rng." else "pd."
                    expression = f"{engine_prefix}{engine_call}"
                    context[var_name] = safe_eval(expression)
            question = evaluate_fstring(question, context) #question.format(**context)
            for p in propositions:
                pexpect =  p.get("expected", '' if quiz_type=='mcq-template' else 0)
                ptype = p.get("type", bool if "mcq" in quiz_type else float)
                ptype = TYPE_MAP.get(ptype, ptype)
                # pexepect can be a f-string or the direct formula (without {})
                #p["expected"] = ptype(eval(pexpect,{}, context)) if isinstance(pexpect, str) else pexpect
                # Previous eval replaced by 2 lines below
                try:
                    if not '{' in pexpect: pexpect = f'{{ {pexpect} }}'
                    p["expected"] = ptype(evaluate_fstring(pexpect, context)) if isinstance(pexpect, str) else pexpect
                    #if isinstance(panswer, str) and (panswer.startswith('f"') or panswer.startswith("f'")): 
                    #p["answer"] = str(eval(panswer,{},context))
                    p['answer'] = evaluate_fstring(p['answer'], context) if isinstance(p['answer'], str) else p['answer']
                    p['proposition'] = evaluate_fstring(p['proposition'], context) if isinstance(p['proposition'], str) else p['proposition']
                    p['tip'] = evaluate_fstring(p['tip'], context) if isinstance(p['tip'], str) else p['tip']
                except:
                    print('⚠️ ' + _("Error evaluating expressions"))
                    if len(context) == 0:
                        print(_("This is a template question, but your context " \
                        "seems empty (no variables found or passed: check that)"))
            quiz_type = quiz_type.split('-')[0]
            #print(quiz_type, pexpect, propositions, "panswer", panswer, p["answer"])
            
        #get_quiz(entry, encoded=self.encoded, encrypted=self.encrypted)

        random.shuffle(propositions)
        # Réponses par défaut
        self.user_answers[quiz_id] = {p["label"]:False if quiz_type=="mcq" else 0 for p in propositions} 


        rows, answer_widgets, question = self.build_answer_widgets(question, quiz_type, propositions)

        # -------------------------
        # Boutons
        # -------------------------
        btn_validate = widgets.Button(description=_("Submit"), button_style="primary", icon="check")
        btn_reset    = widgets.Button(description="Reset", button_style="warning", icon="refresh")
        btn_tips     = widgets.Button(description="Tips", button_style="info", icon="check-circle")
        btn_correct  = widgets.Button(description=_("Correction"), button_style="success", icon="check-circle")

        btn_correct.layout.display = "none" if (self.exam_mode or self.test_mode) else "inline-flex"
        btn_tips.layout.display = "none" if self.exam_mode else "inline-flex"

        buttons = widgets.HBox([btn_validate, btn_reset, btn_tips, btn_correct])
        buttons.layout.margin = "8px 0 0 0"


        # -------------------------
        # Callbacks
        # -------------------------
        def on_validate(_event):
            self.register_activity()
            self.quiz_counts[quiz_id] += 1
            msg = ""
            user_answers = {p["label"]:w.value for w, p in zip(answer_widgets, propositions)} 
                                                            #on construit le dictionnaire 
                                                            #des labels:réponse utilisateur
                                                            #we build the dictionary #labels:user response
            if context: user_answers['context'] = context
            user_answers['tips'] = (self.quiz_tips_counts[quiz_id], self.tips_penalty)
            self.user_answers[quiz_id] = user_answers
            #display(self.exam_mode, allContainExpected, self.user_answers[quiz_id])

            if (not self.exam_mode) and allContainExpected:
                score, total = self.compute_score(propositions, user_answers, quiz_type, constraints=constraints, weights=self.weights) #  compute_score()
                #score = score - self.quiz_tips_counts[quiz_id]*abs(self.tips_penalty)
                self.quiz_results[quiz_id] = score / total
                #msg += f"propositions {propositions}" 
                self.score_global = 20 * sum(self.quiz_results.values()) / len(self.quiz_results)

            msg += _("Attempt No.{n} on {r}").format(n=self.quiz_counts[quiz_id], r=self.retries+1)

            if self.quiz_counts[quiz_id] >= self.retries + 1:
                msg += _("<br><b>😔 Maximum number of attempts reached</b>")
                for btn in [btn_validate, btn_tips, btn_reset]:
                    btn.disabled = True
                    btn.icon = "ban"
            
            if (not self.exam_mode) and (not noscore) and allContainExpected:
                msg += f"<h3>Score : <b>{smart_fmt(score)} / {smart_fmt(total)}</b></h3>" #"<h3>Score : <b>{score:.2f}/{total:.2f}</b></h3>"
                if score == total:
                    msg += "🎉 Bravo!"
                else:
                    if  score == total -  self.quiz_tips_counts[quiz_id]*abs(self.tips_penalty):
                        if self.quiz_tips_counts[quiz_id] ==1:
                            msg += _("🎉 Good answers, but ⚠️ 1 tip was used.")
                        else:
                            msg += _("🎉 Good answers, but ⚠️ {ntips} tips were used.").format(ntips=self.quiz_tips_counts[quiz_id])
                    else:
                        msg += _("⚠️ Everything is not correct.")
            if (not self.exam_mode) and (not allContainExpected):
                msg += _("<br>⚠️ No answers in quiz file: no score calculation.")

            output.clear_output()
            with output:
                display(widgets.HTML(msg))

            if self.sheetTransfer:
                """if quiz_type == "mcq":
                    answers = {p.get("label"): w.value for w, p in zip(answer_widgets, propositions)}
                else:
                    answers = {propositions[0].get("label"): answer_widgets[0].value}"""
                #answers = {p.get("label"): w.value for w, p in zip(answer_widgets, propositions)}
                #if context: answers['context'] = context
                
                try:
                    score = 0 if self.exam_mode else score / total
                except NameError:
                    score = 0
                    
                self.record_event(
                    event_type="validate_exam" if self.exam_mode else "validate",
                    quiz_id=quiz_id,
                    parameters = self._getParameters(),
                    answers=user_answers, #answers, 
                    score=score
                )

        def on_reset(_event):
            self.register_activity()
            for w in answer_widgets:
                if hasattr(w, "value"):
                    w.value = False if quiz_type == "mcq" else 0
            output.clear_output()

        def on_tips(_event):
            self.register_activity()
            output.clear_output()
            with output:
                if self.quiz_counts[quiz_id] == 0: 
                    display(Markdown(_("\n**⚠️ Try it at least once before asking for tips!**")))
                    return
                self.quiz_tips_counts[quiz_id] += 1
                display(Markdown(_(f"\n**⚠️ Each request for a hint results in a penalty of {self.tips_penalty},** "
                f"**for a total of { round(self.quiz_tips_counts[quiz_id]*self.tips_penalty,2)} so far.**")))
                tips_idx = np.random.choice(range(0,len(propositions)), self.nb_tips, replace=False)
                for k, idx in enumerate(tips_idx):
                    t = propositions[idx].get('tip', "Sorry no tip found at random...")
                    display(Markdown(f"ℹ️ **Tip {k}** — {t}"))
                return    
                if quiz_type in ["mcq", "mcq-template"]:
                    for w, p in zip(answer_widgets, propositions):
                        if w.value != p.get("expected", False) and p.get("tip"):
                            display(Markdown(f"ℹ️ **{p.get('label','')}** — {p['tip']}"))
                else:
                    for w, p in zip(answer_widgets, propositions):
                        pexpected = float(p.get("expected", 0))
                        diff = abs(w.value - pexpected)
                        tol = max(p.get("tolerance_abs", 0), 
                              p.get("tolerance", 0) * abs(pexpected))                  
                        if (diff> tol) and p.get("tip"):
                            display(Markdown(f"ℹ️ **{p.get('label','')}** — {p['tip']}"))
                        """tip = p.get("tip")
                        if tip:
                             #display(Markdown(f"ℹ️ {tip}"))"""
                        
        def corriger(_event):
            for cb in checkboxes:
                cb.disabled = True
                cb.remove_class("match")
                cb.remove_class("mismatch")

                if cb.value == cb.expected:
                    cb.add_class("match")
                else:
                    cb.add_class("mismatch")

        def numeric_answer_is_correct(answer, prop):
            pexpected = float(prop.get("expected", 0))
            diff = abs(answer - pexpected)
            tol = max(prop.get("tolerance_abs", 0), 
                      prop.get("tolerance", 0.01) * abs(pexpected)) 
            val= True if diff <= tol else False
            return val


        def on_correct(_event):
            self.register_activity()
            if not allContainExpected:
                msg = _("<br>⚠️ no answers in the quiz file: no possible correction.")
                output.clear_output()
                with output:
                    display(widgets.HTML(msg))
                return
                        
            score, total = self.compute_score(propositions, self.user_answers[quiz_id], quiz_type, constraints=constraints, weights=self.weights) #  compute_score()
            msg = f"<h3>Score : <b>{smart_fmt(score)}/{smart_fmt(total)}</b></h3>" #"<h3>Score : <b>{score}/{total}</b></h3>"
            output.clear_output()
            with output:
                display(widgets.HTML(msg))
                if quiz_type == "mcq":
                    for r, w, p in zip(rows, answer_widgets, propositions):
                        if 'weights' in p.keys(): 
                            pweights = p['weights'] # Because the tuple is not hashable and stored as a string
                            prop_weights = { 
                                (True, True): pweights.get("(True, True)", 1.0),
                                (True, False): pweights.get("(True, False)", -1.0),
                                (False, True): pweights.get("(False, True)", 0.0),
                                (False, False): pweights.get("(False, False)", 0.0)
                                }
                        else:
                            prop_weights = self.weights # If not stored in the proposal, use default weights
                        #w.remove_class("match")
                        #w.remove_class("mismatch")
                        w.add_class("custom")
                        if w.value == p.get("expected", False):
                            correct = "✅ " + _("Good answer") + f" ({p.get('correctAnswerPoints', prop_weights[(w.value, w.value)])} points)"
                            #w.add_class("match")
                        else:
                            correct = "❌ " + _("Bad answer") + f" ({p.get('incorrectAnswerPoints', prop_weights[(w.value, not w.value)])} points)"
                            #w.add_class("mismatch")
                        answer = to_html(p.get("answer"))
                        r.children[1].value = correct + f"{' -- ' + answer if answer else ''}"
                        
                    if constraints:
                        for c in constraints:
                            if c["type"] == "XOR": 
                                display(Markdown(_("⚠️ The answers to {props} are necessarily different, malus: {malus} points").format(props=c['indexes'], malus=c['malus']) ))
                            elif c["type"] == "SAME": 
                                display(Markdown(_("⚠️ The answers to {props} are necessarily identical, malus: {malus} points").format(props=c['indexes'], malus=c['malus'])))
                            elif c["type"] == "IMPLY": 
                                display(Markdown(_("⚠️ The answer {prop0} true implies that {prop1} is true, malus: {malus} points").format(prop0=c['indexes'][0], prop1=c['indexes'][1], malus=c['malus'])))
                            elif c["type"] == "IMPLYFALSE": 
                                display(Markdown(_("⚠️ The answer {prop0} true implies that {prop1} is necessarily false, malus: {malus} points").format(prop0=c['indexes'][0], prop1=c['indexes'][1], malus=c['malus'])))
                else:  #numeric
                    for r, w, p in zip(rows, answer_widgets, propositions):
                        """pexpect =  p["expected"]
                        w.value = eval(pexpect,{},context) if isinstance(pexpect, str) else pexpect"""
                        answer = to_html(p.get("answer"))
                        is_correct = numeric_answer_is_correct(w.value, p)
                        r.children[1].value = f"{'✅' if is_correct else '❌'}" + ' ' + _("Solution: ") + str(p["expected"]) + f"{' -- ' + answer if answer else ''}"
                        
            self.quiz_correct[quiz_id] = 1
            for btn in [btn_validate, btn_tips, btn_reset]:
                btn.disabled = True
                btn.icon = "ban"

            if self.sheetTransfer:

                user_answers = {p["label"]:w.value for p,w in zip(propositions,answer_widgets)} 
                if context: user_answers['context'] = sanitize_dict(context)
                
                self.record_event(event_type="correction", quiz_id=quiz_id, parameters=self._getParameters(),
                                  answers=user_answers, score=1)

        # -------------------------
        # Binding
        # -------------------------
        btn_validate.on_click(on_validate)
        btn_reset.on_click(on_reset)
        btn_tips.on_click(on_tips)
        btn_correct.on_click(on_correct)

        # -------------------------
        # Affichage final
        # -------------------------
        from .convert_utils import normalize_md
        #if has_markdown_img_link(question):
        #    question = normalize_md(question)
        #   #question = convert_markdown_images_to_html(question)
        # # Now the convert_markdown_images, which embeds the base64 data, is included by default in to_html
        question = normalize_md(question)
        question_html = to_html(question)
        #!print("question_html", question_html)
        output = widgets.Output(width='100%')
        container = widgets.VBox([
            self.style,
            widgets.HTMLMath(f"<h3>{question_html}</h3>", layout=widgets.Layout(width='100%', display='block')),  #.format(**context)), Pour extension future 
            widgets.VBox(rows),
            widgets.HTML("<div style='height:20px'></div>"),
            buttons,
            output
        ])
        container.add_class("mcq-container")


        output.clear_output()
        display(container)

        if not IS_MYSTRAL:
            display(Javascript("""
                if (window.MathJax && MathJax.typesetPromise) {
                    MathJax.typesetPromise();
                }
            """))

        #return container
    

    def exam_show(self, exam_title="", questions=None, shuffle=False, nb=None):
        """
        Displays an exam from a set of questions and returns the list of selected questions.

        Settings
        ----------
        exam_title: str, default ""
            Used to identify the exam
        questions: list[str] or None
            List of question labels (e.g. "quiz1", "quiz2").
            If None, use all questions from the bank.
        shuffle: bool, default False
            If True, shuffles the order of questions before displaying.
        nb: int or None
            If different from None, randomly draws number of distinct questions
            among all the questions available.

        Returns
        -------
        list[str]
            List of labels of the questions actually displayed,
            in the order of presentation.

        """
        from IPython.display import display, Markdown, HTML
        from ipywidgets import Output

        # 1. Base de questions
        if questions is None:
            qlist = list(self.available_quizzes())
        else:
            qlist = list(questions)

        # 2. Tirage aléatoire de nb questions
        qlist_out = qlist
        if nb is not None:
            if nb > len(qlist):
                raise ValueError(_("number is greater than the number of available questions"))
            qlist_out = []  # if drawing number of questions in qlist, we will store these questions in qlist_out 
                            # # because some questions (with context) cannot be displayed 
                            # # we cannot sort based on types, because we do not have access to them 
                            # # at this level in the encrypted case
        else:
            nb = len(qlist)
            #qlist = random.sample(qlist, nb)"""

        # 3. shuffle if requested
        if shuffle:
            random.shuffle(qlist)

        # 4. Display exam
        if exam_title != "": 
            display(HTML(f"<h2> {exam_title} </h2>"))
        m = 0
        for n, label in enumerate(qlist):
            try:                
                display(HTML(f"<h3> Question {m+1} </h3>"), display_id="q_"+str(n)) # ({label})
                self.show(label,noscore=True)
                qlist_out.append(label)
                m = m + 1
                if len(qlist_out) == nb: break
            except: 
                # Clears previous question label
                update_display(HTML(''), display_id="q_"+str(n))
        
        # 5. Return the list of displayed questions
        if self.sheetTransfer:  
            exam = exam_title if exam_title != "" else "exam"
            self.record_event(event_type="starting", quiz_id=exam, parameters=self._getParameters(),
                              answers=qlist_out, score=0)
        return qlist_out
    
    def exam_result(self, qlist, marking_scheme=None):
        allquizzes = [q for q in self.quiz_bank.keys() if q != "title"]
        if marking_scheme is not None: 
            marking_scheme = {q:1 if q not in marking_scheme.keys() else marking_scheme[q] for q in allquizzes }
        else:
            marking_scheme = {q:1 for q in allquizzes}
        for n,quiz_id in enumerate(qlist):    
            print(f"Question {n} : {self.quiz_results[quiz_id]*marking_scheme[quiz_id]} sur {marking_scheme[quiz_id]}")
        print('-'*22)    
        ponder = [ marking_scheme[q]*self.quiz_results[q]  for q in qlist] 
        marking_scheme_exam = [ marking_scheme[q]  for q in qlist] 
              
        print(_("Score out of 20: "), sum(ponder)/sum(marking_scheme_exam)*20)
                  

    # ---------------------------
    # YAML loader / helpers
    # ---------------------------
    
    @classmethod
    def from_yaml(cls, path, default_quiz_id=None):
        """
        Creates an instance and loads the bank from a YAML file. 
        If encoded=True, Base64 decodes the file before parsing. 
        :param path: path to quiz_bank.yaml 
        :param default_quiz_id: (optional) id of the quiz to select by default
        """
        
        from .utils import is_base64_encoded_text
        tic = time.perf_counter()
        inst = cls()
        with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        
        inst.quiz_bank = data
        # Détecte si encoded sur la première question
        cle = list(data.keys())[0]
        q = data[cle]["propositions"][0] 
        inst.encoded = is_base64_encoded_text(q)   
        
        # initialise les résultats pour l'ensemble des quiz_id
        inst.quiz_counts = {quiz_id:0 for quiz_id in inst.quiz_bank}
        inst.quiz_tips_counts = {quiz_id:0 for quiz_id in inst.quiz_bank}
        inst.quiz_results = {quiz_id:0 for quiz_id in inst.quiz_bank}
        inst.quiz_correct = {quiz_id:0 for quiz_id in inst.quiz_bank}
        toc = time.perf_counter()
        #print(f"Temps d'exécution from_yaml : {toc-tic:.3f} seconde(s)")
        return inst

    def simpleAuthentification(self):
        from .utils import compute_machine_id
        tic = time.perf_counter()
        self.student.display()  
        toc = time.perf_counter()
        #print(f"Temps d'exécution authentification : {toc-tic:.3f} seconde(s)")
  
    async def googleAuthentify(self):
        from .utils import select_group_and_save
        if IS_JUPYTERLITE:
            from .utils import google_authentify_lite_init,  google_authentify_lite
            google_authentify_lite_init()
            # 30 s was far too short: choosing an account, typing a password and
            # clearing 2FA in the Google popup routinely takes longer than that.
            # On timeout the coroutine returns None and the quiz MUST stay closed.
            info = await google_authentify_lite(timeout=180, domains=self.domains)
        else:
            from .utils import google_authentify
            creds, info = google_authentify(domains=self.domains)

        if not info:
            # No verified identity (timeout, cancelled popup, GSI unavailable).
            # Never open the quiz: the form below would otherwise let anyone in
            # under an arbitrary name, which is unacceptable for a graded test.
            display(Markdown(
                "### \U0001F512 " + _("Google authentication required") + "\n\n"
                + _("No verified identity was obtained, so the quiz cannot start.")
                + " "
                + _("Please re-run this cell and sign in with your Google account.")
            ))
            return

        select_group_and_save(self, self.groups, info)

    def record_event(self, event_type, quiz_id, parameters, answers, score):
        """Sends a row to Google Sheets."""
        
        payload = {
            "notebook_id": self.machine_id,
            "student": self.student.name,
            "quiz_title": quiz_id,
            "timestamp": datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S"), #.isoformat(timespec="seconds"),
            "event_type": event_type,           # "validate" ou "correct"
            "parameters": parameters,
            "answers": answers,                 # dict {label: bool}
            "score": str(score)
        }
        
        try:
            if IS_MYSTRAL:
                import js
                from pyodide.ffi import to_js
                opts = to_js(
                    {"method": "POST", "mode": "no-cors",
                     "body": json.dumps(payload),
                     "headers": {"Content-Type": "text/plain"}},
                    dict_converter=js.Object.fromEntries
                )
                js.fetch(self.SHEET_URL, opts)  # fire-and-forget
            else:
                r = requests.post(
                    self.SHEET_URL,
                    data=json.dumps(payload),
                    headers={"Content-Type": "text/plain"}
                )
        except TypeError as e:
            print(_("⚠️ Be careful of passed parameters that are not json-serializable"))
            print(_("Simplify or convert"), e)
        except Exception as e:
            if ('NetworkError' in str(e)) and not self.exam_mode:
                pass  # Silent NetworkError
            else:
                print(_("⚠️ Submission error:"), e)
            
  

    async def check_alive(self):
        """Async version (to avoid threads --> pyodide"""
        from .utils import get_big_integrity_hash
        
        while not self.stop_event.is_set():
            #if self.keep_alive:
            # send event only if keep_alive and active (no timeout of activity)
            if self.keep_alive and self.is_active():
                parameters = self._getParameters()
                big_hash = get_big_integrity_hash(self, modules = ['main', 'utils'],
                             WATCHLIST=['exam_mode', 'test_mode', 'retries', 'tips_penalty'])
                parameters['get_big_integrity_hash'] = big_hash
                self.record_event("check_integrity", "integrity", parameters, "", 0)
            
            # Asynchronous sleep which does not block the browser
            try:
                # Wait 600s OR until stop_event is activated
                await asyncio.wait_for(self.stop_event.wait(), timeout=self._CHECKALIVE)
            except asyncio.TimeoutError:
                # If the asyncio timeout expires, we simply continue the while loop
                pass

                
    def check_integrity(self):
        import inspect
        print("Source:\n", inspect.getsource(self.check_integrity))        
        check = {
            "exam_mode": self.exam_mode,
            "authentification": self.needAuthentification,
            "transfer": self.sheetTransfer,
            "retries": self.retries
        }
        payload = {
            "notebook_id": self.machine_id,
            "student": self.student.name,
            "quiz_title": "integrity",
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "event_type": "teacher_check",    
            "answers": check,                
            "score": 0
        }
        try:
            if IS_MYSTRAL:
                import js
                from pyodide.ffi import to_js
                opts = to_js(
                    {"method": "POST", "mode": "no-cors",
                     "body": json.dumps(payload),
                     "headers": {"Content-Type": "text/plain"}},
                    dict_converter=js.Object.fromEntries
                )
                js.fetch(self.SHEET_URL, opts)  # fire-and-forget
            else:
                r = requests.post(
                    self.SHEET_URL,
                    data=json.dumps(payload),
                    headers={"Content-Type": "text/plain"}
                )
        except Exception as e:
            print(_("⚠️ Sending error:"), e)


        
    def _make_the_check(self, pw, ARCHIVE_NAME, WORKDIR):
        from .utils import compute_local_hash, _fernet_key_from_password, _sha256_bytes
        import shutil, tarfile

        # --- clé Fernet ---
        key = _fernet_key_from_password(pw.value)
        fernet = Fernet(key)

        # --- reading + decryption ---
        encrypted = Path(ARCHIVE_NAME).read_bytes()
        try:
            tar_bytes = fernet.decrypt(encrypted)
        except:
            raise KeyError("Incorrect password")

        # --- extraction ---
        if WORKDIR.exists():
            shutil.rmtree(WORKDIR)
        WORKDIR.mkdir()
        with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
            tar.extractall(WORKDIR)

        sys.path.insert(0, str(WORKDIR))
        import importlib.util
        chemin_fichier = str(WORKDIR) + "/zutils.py"
        nom_module = "zutils"

        # Charger le module dynamiquement
        spec = importlib.util.spec_from_file_location(nom_module, chemin_fichier)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        # We launch a monitoring daemon, after stopping the first
        #module.do_the_check(self, WORKDIR)
        self._check_task = asyncio.create_task(module.do_the_check(self, WORKDIR))
        #self.stop_check_event = asyncio.Event()    

        # --- Cleaning ---
        del module
        #shutil.rmtree(WORKDIR)
        print(_("✅ Verification performed, data sent, daemon launched"))
        print(f"✅ Deleting {WORKDIR}")

            
    def check_quiz(self, archive="quiz.tar.enc"):
        from .utils import compute_local_hash, _fernet_key_from_password, _sha256_bytes
        import tempfile

        ARCHIVE_NAME = archive
        tmpdir = tempfile.mkdtemp()
        WORKDIR = Path(tmpdir) 
        
        pw = widgets.Password(description="Password")
        btn = widgets.Button(description="Unlock", button_style="primary")
        out = widgets.Output()

        display(widgets.VBox([pw, btn,out]))

        def on_submit(_):
            with out:
                out.clear_output()
                try:
                    if not pw.value:
                        raise ValueError("Empty password")
                    self._make_the_check(pw, ARCHIVE_NAME, WORKDIR)

                except Exception as e:
                    display(Markdown(f"❌ Error: `{e}`"))

        btn.on_click(on_submit)
    
    def load_from_yaml(self, path, default_quiz_id=None):
        """
        Loads the bank from a YAML file. 
        If encoded=True, Base64 decodes the file before parsing. 
        :param path: path to quiz_bank.yaml 
        :param default_quiz_id: (optional) id of the quiz to select by default
        """
        
        from .utils import is_base64_encoded_text, is_encrypted
        from urllib.parse import urlparse

        def _read_from_url(url):
            import requests
            response = requests.get(url)
            response.raise_for_status()
            return response.text

    # --- File-like object (BytesIO, etc.)
        if hasattr(path, "read"):
            path.seek(0) 
            data = yaml.safe_load(path)

        # --- String path or URL
        elif isinstance(path, str):
            parsed = urlparse(path)
            # URL case
            if parsed.scheme in ("http", "https", "ftp"):
                content = _read_from_url(path)
                data = yaml.safe_load(content)
            else: # local file
                with open(path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
        else:
            raise TypeError("Unsupported path type")

        was = """if isinstance(path, BytesIO):
            path.seek(0) # security
            data = yaml.safe_load(path)
        else:
            with open(path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}"""
        
        
        self.quiz_bank = data
        # Detects if encrypted on title
        #print("data.keys()", data.keys())
        if "title" in data.keys():  
            self.encrypted = is_encrypted(data["title"])
        else:
            # Détecte si encoded sur la première question
            cle = list(data.keys())[0]
            q = data[cle]["propositions"][0] 
            self.encoded = is_base64_encoded_text(q)
        
        # initialise les résultats pour l'ensemble des quiz_id
        self.quiz_counts = {quiz_id:0 for quiz_id in self.quiz_bank}
        self.quiz_tips_counts = {quiz_id:0 for quiz_id in self.quiz_bank}
        self.quiz_results = {quiz_id:0 for quiz_id in self.quiz_bank}
        self.quiz_correct = {quiz_id:0 for quiz_id in self.quiz_bank}
        self.user_answers = {quiz_id:{} for quiz_id in self.quiz_bank if quiz_id != "title"}



         
    def __load_quiz(self, quiz_id): 
        """Loads the quiz identified by quiz_id into memory (does not display it)."""
        if quiz_id not in self.quiz_bank:
            raise KeyError(f"Quiz '{quiz_id}' not in bank.")
        entry = self.quiz_bank[quiz_id]
        if not self.encrypted: #non encoded or encoded
            question = entry.get("question", quiz_id)
            quiz_type = entry.get("type", "mcq")
            propositions = entry.get("propositions", {}) or {}
            constraints = entry.get("constraints", {}) or {}

        if self.encoded:
            propositions = decode_dict_base64(propositions)
            
        if self.encrypted:
            raise TypeError(_("The file must not be encrypted."))
            
        return question, quiz_type, propositions, constraints
        
    
    
    def init(self):
        from .utils import compute_machine_id, get_source_integrity_hash, get_full_object_hash
        
        self.machine_id = compute_machine_id()
        if self.SHEET_URL=="":
            self.keep_alive = False
            self.sheetTransfer = False
        else:
            if self.keep_alive:
                #self.init = True
                #print("Waiting for network...", end='')
                parameters = self._getParameters()
                parameters["src_hash"] = get_source_integrity_hash(self.__class__)
                self.record_event("starting", "starting", parameters, "", 0)
                #print("Ready")
        
        if self.needAuthentification and not self.googleAuthentification:
            self.simpleAuthentification()


    # ---------------------------
    # convenience
    # ---------------------------

    def set_exam_mode(self, value=True):
        """Enables/disables exam mode (hides the Correction and Tips button if True)."""
        self.exam_mode = bool(value)
        if value: self.test_mode = not bool(value)
        
    def set_test_mode(self, value=True):
        """Enables/disables test mode (hides the Correction and Tips button if True)."""
        self.test_mode = bool(value)
        if value: self.exam_mode = not bool(value) 

    def set_normal_mode(self):     
        self.test_mode = False
        self.exam_mode = False
        
    def set_sheet_url(self, url=""):
        self.SHEET_URL = url

    def set_weights(self, weights=None):
        # set correction weights
        # eg: quiz.set_weights({(False, True):-2.0})
        # Format: (User_Response, Expected)
        
        default = {(True,True):1, (True,False):-1, (False,True):0, (False,False):0}
        if weights is None:
            print("⚠️ weights must be a dictionary like {(True,True):1, (True,False):-1, (False,True):0, (False,False):0}")
            return 
        
        if not isinstance(weights, dict):
            print("⚠️ weights must be a dict")
            return

        w = {**default, **weights}  # or default | weights # complete with default values
        if set(w) != set(default):
            print(f"⚠️ Invalid key. Allowed keys: {list(default_weights)}")
            return
        if not all(isinstance(v,(int,float)) for v in w.values()):
            print("⚠️ Invalid weights: all values must be int or float")
            return

        self.weights = w

    def available_quizzes(self):
        """Returns the list of quiz ids available in the database."""
        return [key for key in self.quiz_bank.keys() if key != 'title']


    def get_propositions(self, quiz_id):
        """Returns the list of labels (proposals) for the current quiz."""
        propositions = self._load_quiz(quiz_id)
        return list(self.propositions.keys())
