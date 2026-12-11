# %load LabQuiz/utils.py
import yaml, json, base64, sys
import io, asyncio

IS_MYSTRAL = hasattr(sys, '_mystral_env')

if IS_MYSTRAL:
    from . import mystral_widgets as widgets
    from .mystral_widgets import display, Markdown, Javascript
else:
    import ipywidgets as widgets
    from IPython.display import display, Markdown, Javascript
import hashlib, inspect, re, types
from importlib.metadata import metadata
from pathlib import Path
import numpy as np
import pandas as pd
import inspect
from .i18n import _

from types import ModuleType
from typing import Iterable, Tuple

import contextlib



SCOPES = ["openid", "https://www.googleapis.com/auth/userinfo.email", 
          "https://www.googleapis.com/auth/userinfo.profile"]
TOKEN_FILE = "token.json"

"""
pip install google-auth google-auth-oauthlib
"""


def b64_encode(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")

def b64_decode(text: str) -> str:
    return base64.b64decode(text.encode("ascii")).decode("utf-8")


def decode_dict_base64_(s: str) -> dict:
    json_str = base64.b64decode(s[0].encode("ascii")).decode("utf-8")
    return json.loads(json_str)

def decode_dict_base64(encoded_list):
    decoded = []
    for elt in encoded_list:
        json_str = base64.b64decode(elt.encode("ascii")).decode("utf-8")
        decoded.append(json.loads(json_str))
    return decoded

def is_base64_encoded_text(s: str) -> bool:
    try:
        decoded = base64.b64decode(s, validate=True).decode("utf-8")
    except Exception:
        return False

    # Heuristique : texte imprimable
    printable_ratio = sum(c.isprintable() for c in decoded) / len(decoded)
    return printable_ratio > 0.95


def get_macaddress():
    import uuid
    mac = uuid.getnode()
    mac_str = ':'.join(f'{(mac >> ele) & 0xff:02x}' for ele in range(40, -1, -8))
    if (mac >> 40) % 2: mac_str = "00:00:00:00:00:00" #“Probably generated (randomized) MAC address”
    return mac_str

def getUser():
    import os, uuid
    WE_ARE_IN_JUPYTERLITE = "pyodide" in sys.modules or "piplite" in sys.modules
    if IS_MYSTRAL:
        # In Mystral: use localStorage to persist the user ID — avoids any
        # filesystem write that would trigger Tauri's writeFileFromMemfs.
        try:
            import js as _js
            _LS_KEY = "labquiz_user_id"
            user_id = _js.window.localStorage.getItem(_LS_KEY)
            if not user_id:
                user_id = str(uuid.uuid4())
                _js.window.localStorage.setItem(_LS_KEY, user_id)
        except Exception:
            user_id = "erreurUser"
        return user_id
    elif WE_ARE_IN_JUPYTERLITE:
        try:
            id_file = ".labquiz_user_id"
            if os.path.exists(id_file):
                # The existing ID is read
                with open(id_file, "r") as f:
                    user_id = f.read().strip()
            else:
                # A new unique ID is generated
                user_id = str(uuid.uuid4())
                with open(id_file, "w") as f:
                    f.write(user_id)
                # Note: In JupyterLite, the file system is 
                # automatically synced with browser storage.
                # Note : Dans JupyterLite, le système de fichiers est 
                # automatiquement synchronisé avec le stockage du navigateur.
        except Exception as e:
            user_id = "erreurUser"            
        return user_id
    else:   # We are not in JupyterLite
        import os, getpass
        try:
            #user = os.getlogin()
            user = getpass.getuser()
        except:
            user = "erreurUser"
    return user
    
def compute_machine_id():
    import platform
    import hashlib
    raw = "|".join([
        platform.node(),
        platform.system(),
        platform.release(),
        platform.machine(),
        platform.processor(),
        #platform.python_version(),
        getUser(),
        #get_macaddress(),
    ])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]




class StudentForm:
    def __init__(self, groups=[]):
        self.name = None
        self.output = widgets.Output()
        self.groups = groups

        self.student_lastname = widgets.Text(
        placeholder=_("FAMILY NAME"),
        description=_("FAMILY NAME:"),
        style={'description_width': '70px'},
        layout=widgets.Layout(width="250px"),
        continuous_update=True
    )   
        self.student_firstname = widgets.Text(
        placeholder=_("First name"),
        description=_("First name:"),
        style={'description_width': '70px'},
        layout=widgets.Layout(width="250px"),
        continuous_update=True
    )
        self.group = widgets.Dropdown(
        options=['--'] + self.groups,
        description=_("Group/Class:"),
        style={'description_width': '70px'},
        layout=widgets.Layout(width="250px")
    )

        self.save_name_button = widgets.Button(
        description=_("Save"),
        button_style="info",
        icon="check"
    )
    
        self.student_firstname.observe(self.validate, "value")
        self.student_lastname.observe(self.validate, "value")
        if self.groups: self.group.observe(self.validate, names="value")
        
        self.save_name_button.on_click(self.on_save)
        self.student_firstname.on_submit(self.on_submit) 
        self.student_lastname.on_submit(self.on_submit)
        
        self.validate(None)  # Attend la synchro - disabled au départ


    def on_submit(self, _button):
        self.on_save(None)
    
    
    def validate(self, _button):

        self.save_name_button.disabled =  not (
            (self.student_firstname.value.strip() != '')
            and (self.student_lastname.value.strip() != '')
            and (self.group.value in self.groups if self.groups else True)
        )

    def on_save(self, _button):
        sname = (
            self.student_lastname.value.replace(",", "").strip().upper()
            + ", "
            + self.student_firstname.value.replace(",", "").strip().title()
        )
        self.name = sname
        if self.groups:
            self.name = sname + ", " + str(self.group.value)

        if len(self.name.strip()) <= 1:
            import time
            time.sleep(0.3)
            self.on_save(_button)
        
        with self.output:
            self.output.clear_output()
            text = _("✔️ **Name recorded**") + f" `{sname.strip()}`"
            text += ', ' + _('Class/Group: ') +f"{self.group.value}" if self.groups else ""
            display(Markdown(text))

    
    def display(self):
        enter_msg = _("Enter your first name and LAST NAME here.")
        if self.groups:
            enter_msg += _(" Then, select your group.")
        children = [self.student_firstname, self.student_lastname] + ([self.group] if self.groups else [])
        form = widgets.VBox([
            widgets.HTML("<h2 style='margin-top: 0; margin-bottom: 0; line-height: 1.2;'> {enter_msg} </h2>".format(enter_msg=enter_msg)),
            #widgets.HTML("<b> &nbsp;&nbsp;&nbsp; ⚠️ (appuyez sur Entrée pour valider) </b>"),
            widgets.HBox(children),
            self.save_name_button,
            self.output
           ])

        display(form)

###

def google_authentify(domains=None):
    # Only imported if google_authentify is used
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token

    try:
        flow = InstalledAppFlow.from_client_secrets_file(
            "client_desktop.json",
            SCOPES
        )
        f = io.StringIO()

        with contextlib.redirect_stdout(f):
            creds = flow.run_local_server(
                host="127.0.0.1",
                port=8080,
                #timeout_seconds=120,
                #success_message="Authentification réussie. Vous pouvez fermer cette fenêtre."
            )
        
    except Exception as e:
        raise RuntimeError(_("Authentication failed or canceled")) from e

    # Vérification identité
    info = id_token.verify_oauth2_token(
        creds.id_token,
        google_requests.Request()
    )

    email = info["email"]
    domain = email.split("@")[-1]

    if domains is not None:
        if domain not in domains:
            print(_("User authentified, but"))
            raise PermissionError(_("Access denied for"), email)
    #print("info", info) # DEBUG
    return creds, info


def _on_bc_message(event):
    """Receives the message from the main thread via BroadcastChannel."""
    global _auth_data, _auth_event
    try:
        data = json.loads(str(event.data))
        _auth_data = data
        _auth_event.set()
        #print("✅ Message received through BroadcastChannel:", data)
    except Exception as e:
        print(f"Erreur parsing BroadcastChannel: {e}")


def google_authentify_lite_init():
    import js
    from pyodide.ffi import create_proxy

    global _auth_event, _auth_data, _bc, _bc_proxy, _auth_cb_proxy
    _auth_event = asyncio.Event()
    _auth_data = {}

    if IS_MYSTRAL:
        # Pyodide runs in the main thread in Mystral.
        # BroadcastChannel never delivers to the same browsing context → use a
        # direct globalThis callback that JS can call synchronously.
        def _receive_auth(user_data_str):
            global _auth_data, _auth_event
            try:
                data = json.loads(str(user_data_str))
                _auth_data.update(data)
                _auth_event.set()
            except Exception as e:
                print(f"[auth] callback error: {e}")

        _auth_cb_proxy = create_proxy(_receive_auth)
        js.globalThis._mystral_auth_callback = _auth_cb_proxy
    else:
        # JupyterLite: Pyodide runs in a Worker → BroadcastChannel is cross-context ✓
        _bc = js.BroadcastChannel.new("google_auth_channel")
        _bc_proxy = create_proxy(_on_bc_message)
        _bc.onmessage = _bc_proxy
    
async def get_check_user_info(timeout=30, domains=None):
    """Waits for BroadcastChannel signal — no polling necessary."""
    try:
        await asyncio.wait_for(_auth_event.wait(), timeout=timeout)
        if domains is not None:
            domain = _auth_data.get('hd', '')
            if domain not in domains:
                print(_("User authentified, but"))
                raise PermissionError(_("Access denied for"), _auth_data.get('email', ''))
        return dict(_auth_data)
    except asyncio.TimeoutError:
        print("⏱ Timeout")
        return None    

async def _google_authentify_tauri(domains=None):
    """Google sign-in for the Tauri desktop build.

    Google forbids OAuth from an embedded webview, so inside WKWebView the GSI
    button answers 403, One Tap reports `browser_not_supported` and the popup is
    refused.  No origin or CSP setting can change that: the restriction is on the
    browser engine.  The flow Google supports for an installed application is the
    loopback flow, implemented on the Rust side (src-tauri/src/google_auth.rs):
    the system browser signs the user in and redirects to http://127.0.0.1:<port>,
    which the app listens on.  Rust returns the id_token; we only decode it.
    """
    import js as _js
    import base64 as _b64

    try:
        with open("client_desktop.json", 'r') as f:
            cfg = json.load(f)
        section = cfg.get('installed') or cfg.get('web') or {}
        client_id = section['client_id']
        client_secret = section.get('client_secret', '')
    except Exception:
        raise RuntimeError(_("Missing or malformed client_desktop.json file"))

    container = _js.document.createElement('div')
    container.style.setProperty('padding', '8px')
    container.style.setProperty('font-family', 'sans-serif')
    container.style.setProperty('font-size', '14px')
    _out = _js.globalThis.__mystral_cell_output
    (_out if _out is not None else _js.document.body).appendChild(container)
    container.textContent = '\U0001F310 ' + _(
        "Sign in with Google in the browser window that just opened."
    )

    # Pre-select the account chooser when the quiz targets exactly one domain.
    # Only a hint -- the domain is still verified below.
    hosted = domains[0] if domains and len(domains) == 1 else ''
    _js.eval("""
        globalThis._mystral_google_login = function() {{
            return window.__TAURI_INTERNALS__.invoke('google_login', {{
                clientId: {cid}, clientSecret: {csec}, hostedDomain: {hd}
            }});
        }};
    """.format(cid=json.dumps(client_id),
               csec=json.dumps(client_secret),
               hd=json.dumps(hosted)))

    try:
        id_token = str(await _js.globalThis._mystral_google_login())
    except Exception as e:
        container.textContent = '\u274c ' + _("Google authentication failed") + f': {e}'
        print(f'[auth] tauri loopback login failed: {e}')
        return None

    try:
        payload_b64 = id_token.split('.')[1].replace('-', '+').replace('_', '/')
        pad = (4 - len(payload_b64) % 4) % 4
        payload = json.loads(_b64.b64decode(payload_b64 + '=' * pad).decode())
    except Exception as e:
        container.textContent = '\u274c ' + _("Could not read the Google identity token")
        print(f'[auth] id_token decode error: {e}')
        return None

    _auth_data.update({
        'family_name': payload.get('family_name', ''),
        'given_name':  payload.get('given_name', ''),
        'email':       payload.get('email', ''),
        'hd':          payload.get('email', '').split('@')[-1],
    })
    container.textContent = '\u2705 ' + _("Connected")
    _auth_event.set()

    if domains is not None and _auth_data.get('hd', '') not in domains:
        print(_("User authentified, but"))
        raise PermissionError(_("Access denied for"), _auth_data.get('email', ''))
    return dict(_auth_data)


async def google_authentify_lite(timeout=120, domains=None):

    global _auth_event, _auth_data
    global _gsi_load_proxy, _gsi_error_proxy, _gsi_cb_proxy, _submit_proxy  # prevent GC
    _auth_event.clear()
    _auth_data.clear()

    # Tauri desktop: GSI cannot work in an embedded webview (see the helper's
    # docstring).  Delegate to the native loopback flow and skip GSI entirely.
    # The web path below is unchanged.
    if IS_MYSTRAL:
        import js as _js_probe
        if bool(_js_probe.eval("typeof window.__TAURI_INTERNALS__ !== 'undefined'")):
            return await _google_authentify_tauri(domains=domains)

    try:
        with open("client_web.json", 'r') as f:
            out = json.load(f)
        client_id = out['web']['client_id']
    except Exception as e:
        raise RuntimeError(_("Missing or malformed client_web.json file"))

    if IS_MYSTRAL:
        # ── Mystral path ────────────────────────────────────────────────────
        # display(Javascript(...)) is NOT forwarded to JS in Mystral's output
        # pipeline.  We use the js module directly:
        #   • container DOM element created via Python (no HTML widget needed)
        #   • GSI script injected via document.createElement – with onerror
        #   • credential decoded in Python (no BroadcastChannel, no JSON relay)
        import js as _js
        from pyodide.ffi import create_proxy
        import base64 as _b64

        # Create button container and attach it to the current cell's output
        container = _js.document.createElement('div')
        container.style.setProperty('min-width', '200px')
        container.style.setProperty('min-height', '50px')
        container.style.setProperty('padding', '4px')
        container.textContent = 'Loading Google button...'

        output_area = _js.globalThis.__mystral_cell_output
        if output_area is not None:
            output_area.appendChild(container)
        else:
            _js.document.body.appendChild(container)
        _js.globalThis._mystral_gsi_container = container  # keep alive in JS

        # Python callback: receives the Google credential response object
        def _gsi_credential_callback(r_obj):
            try:
                credential = str(r_obj.credential)
                payload_b64 = (credential.split('.')[1]
                               .replace('-', '+').replace('_', '/'))
                pad = (4 - len(payload_b64) % 4) % 4
                payload = json.loads(
                    _b64.b64decode(payload_b64 + '=' * pad).decode()
                )
                _auth_data.update({
                    'family_name': payload.get('family_name', ''),
                    'given_name':  payload.get('given_name', ''),
                    'email':       payload.get('email', ''),
                    'hd':          payload.get('email', '').split('@')[-1],
                })
                container.textContent = '✅ Connecté'
                _auth_event.set()
            except Exception as e:
                container.textContent = f'❌ Credential callback error: {e}'
                print(f'[auth] credential callback error: {e}')

        _gsi_cb_proxy = create_proxy(_gsi_credential_callback)
        _js.globalThis._mystral_gsi_cb = _gsi_cb_proxy  # keep alive in JS

        # onload: initialize and render the Google Sign-In button
        def _on_gsi_load(*args):
            try:
                origin = str(_js.eval("window.location.origin"))
                print(f'[auth] GSI origin = {origin}')
                # In Tauri/WKWebView, window.open() from a cross-origin iframe is blocked,
                # so the GSI button popup never opens.  auto_select:true lets users with a
                # cached Google session sign in silently (the only working path in WKWebView).
                # On web we require an explicit click so a shared device cannot silently
                # sign in as the wrong user.
                is_tauri = bool(_js.eval(
                    "typeof window.__TAURI_INTERNALS__ !== 'undefined'"
                ))
                auto_sel = "true" if is_tauri else "false"
                _js.eval(f"""
                    google.accounts.id.initialize({{
                        client_id: "{client_id}",
                        callback: globalThis._mystral_gsi_cb,
                        auto_select: {auto_sel}
                    }});
                    google.accounts.id.renderButton(
                        globalThis._mystral_gsi_container,
                        {{theme: "outline", size: "large"}}
                    );
                """)
                print(f'[auth] GSI initialised (auto_select={{auto_sel}})')
            except Exception as e:
                container.textContent = f'❌ {_("GSI init error")}: {e}'
                print(f'[auth] GSI init error: {e}')

        def _on_gsi_error(event=None):
            # GSI script unavailable (network error, CSP, …).
            # Authentication is mandatory — no fallback form.
            print('[auth] GSI script failed to load – authentication blocked')
            container.textContent = ''
            container.style.setProperty('padding', '10px')
            container.style.setProperty('font-family', 'sans-serif')
            container.style.setProperty('font-size', '14px')
            container.style.setProperty('color', '#b91c1c')
            container.style.setProperty('border', '1px solid #fca5a5')
            container.style.setProperty('border-radius', '6px')
            container.style.setProperty('background', '#fff1f2')
            container.style.setProperty('max-width', '360px')
            _title = _('Google authentication required')
            _msg1  = _('Connection to Google is unavailable (network, CSP…).')
            _msg2  = _('The quiz cannot start without identification.')
            container.innerHTML = (
                f'<strong>🔒 {_title}</strong><br>'
                f'<span style="font-size:13px;color:#374151;">'
                f'{_msg1}<br>{_msg2}'
                f'</span>'
            )
            # Do NOT set _auth_event — the coroutine will time out,
            # which is the correct behaviour (no anonymous access).

        # If GSI was already loaded in a previous run, re-use it directly
        already_loaded = bool(_js.eval(
            "typeof google !== 'undefined' && typeof google.accounts !== 'undefined'"
        ))
        if already_loaded:
            _on_gsi_load()
        else:
            # Inject a <script> tag — the ONLY approach that works everywhere.
            # A <script> tag performs an opaque subresource fetch: no Origin header
            # is sent, so Google's server never needs to add CORS headers and the
            # browser imposes no CORS check.  pyfetch / XHR both fail because
            # accounts.google.com/gsi/client returns no Access-Control-Allow-Origin.
            _gsi_future = asyncio.get_event_loop().create_future()

            def _on_script_load(*_a):
                if not _gsi_future.done():
                    _gsi_future.set_result(True)

            def _on_script_error(*_a):
                if not _gsi_future.done():
                    _gsi_future.set_result(False)

            _gsi_load_proxy  = create_proxy(_on_script_load)
            _gsi_error_proxy = create_proxy(_on_script_error)

            script_el = _js.document.createElement('script')
            script_el.src = "https://accounts.google.com/gsi/client"
            script_el.addEventListener('load',  _gsi_load_proxy)
            script_el.addEventListener('error', _gsi_error_proxy)
            container.textContent = 'Connexion Google...'
            _js.document.head.appendChild(script_el)

            try:
                ok = await asyncio.wait_for(_gsi_future, timeout=15)
                if ok:
                    _on_gsi_load()
                else:
                    print('[auth] GSI script failed to load – showing fallback form')
                    _on_gsi_error()
            except asyncio.TimeoutError:
                print('[auth] GSI script load timeout – showing fallback form')
                _on_gsi_error()

    else:
        # ── JupyterLite path ─────────────────────────────────────────────────
        # Pyodide runs in a Worker → BroadcastChannel is cross-context ✓
        login_container = widgets.HTML(
            value='<div id="google-btn-container" '
                  'style="min-width:200px;min-height:50px;">'
                  'Chargement du bouton Google...</div>'
        )
        display(login_container)

        js_setup = f"""
        (function() {{
            function b64u(str) {{
                str = str.replace(/-/g,'+').replace(/_/g,'/');
                return decodeURIComponent(atob(str).split('').map(
                    c=>'%'+c.charCodeAt(0).toString(16).padStart(2,'0')).join(''));
            }}
            // Avoid duplicate script injection on re-run
            if (document.querySelector('script[src="https://accounts.google.com/gsi/client"]')
                && typeof google !== 'undefined' && google.accounts) {{
                // Already loaded: just re-render the button
                try {{
                    const _c = document.getElementById("google-btn-container");
                    google.accounts.id.renderButton(_c, {{theme:"outline",size:"large"}});
                }} catch(e) {{}}
                return;
            }}
            const s = document.createElement('script');
            s.src = "https://accounts.google.com/gsi/client";
            s.onload = () => {{
                google.accounts.id.initialize({{
                    client_id: "{client_id}",
                    callback: r => {{
                        const p = JSON.parse(b64u(r.credential.split('.')[1]));
                        const userData = JSON.stringify({{
                            family_name: p.family_name,
                            given_name:  p.given_name,
                            email:       p.email,
                            hd:          p.email.split('@')[1]
                        }});
                        const bc = new BroadcastChannel("google_auth_channel");
                        bc.postMessage(userData);
                        bc.close();
                        const _c = document.getElementById("google-btn-container");
                        if (_c) _c.innerHTML = "✅ Connected";
                    }}
                }});
                const _btn_c = document.getElementById("google-btn-container");
                google.accounts.id.renderButton(_btn_c, {{theme:"outline",size:"large"}});
            }};
            s.onerror = () => {{
                const _c = document.getElementById("google-btn-container");
                if (_c) _c.textContent = "❌ Script Google Sign-In non chargeable";
            }};
            document.head.appendChild(s);
        }})();
        """
        display(Javascript(js_setup))

    try:
        await asyncio.wait_for(_auth_event.wait(), timeout=timeout)
        if domains is not None:
            domain = _auth_data.get('hd', '')
            if domain not in domains:
                print(_("User authentified, but"))
                raise PermissionError(_("Access denied for"), _auth_data.get('email', ''))
        return dict(_auth_data)
    except asyncio.TimeoutError:
        print("⏱ Timeout")
        return None


def select_group_and_save(self, groups, info):

    def validate(_button):
        save_button.disabled =  not (
            group.value in groups if groups else True
        )

    def on_save(_button):
        sname = (
            info['family_name'].replace(",", "").strip().upper()
            + ", "
            + info['given_name'].replace(",", "").strip().title()
        )
        self.student.name = sname
        if groups: 
            self.student.name = sname + ", " + str(group.value)
        domain = ".".join(info['hd'].split('.')[-2:])
        self.internetOK += '_' + domain

        with output:
            output.clear_output()
            text = "</br>" + _("✔️ **Name recorded**") + f" `{sname.strip()}`"
            text += ', ' + _('Class/Group: ') +f"{group.value}" if groups else ""
            display(Markdown(text))

    output = widgets.Output()
    group = widgets.Dropdown(
            options=['--'] + groups,
            description=_("Group/Class:"),
            style={'description_width': '70px'},
            layout=widgets.Layout(width="250px")
        )

    save_button = widgets.Button(
            description=_("Save"),
            button_style="info",
            icon="check",
            disabled=True
        )

    if groups: 
        group.observe(validate, names="value")
        save_button.on_click(on_save)

        enter_msg = _("Identification done. <br>Now, please select your class or group.")
        form = widgets.VBox( 
            [ 
                widgets.HTML("<h3 style='margin-top: 0; margin-bottom: 0; line-height: 1.2;'> {enter_msg} </h2>".format(enter_msg=enter_msg)),
                widgets.HBox([group, save_button]),
                output
            ])
        display(form)
    else:
        on_save(None)



def sanitize_dict(d):
    out = {}
    if any( inspect.ismodule(v) for v in d.values() ):
        out = {"modules":{}}

    for k, v in d.items():

        # Modules
        if isinstance(v, types.ModuleType):
            out["modules"][k] = v.__name__

        # NumPy arrays
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()

        # NumPy scalars
        elif isinstance(v, np.generic):
            out[k] = v.item()

        # Pandas
        elif isinstance(v, (pd.DataFrame, pd.Series)):
            out[k] = v.to_dict() if hasattr(v, "to_dict") else v.tolist()

        # Other non serializable objects → string. // Autres objets non sérialisables → string
        elif hasattr(v, "__dict__"):
            out[k] = str(v)

        #  JSON native types
        else:
            out[k] = v

    return out



###
def get_source_integrity_hash(cls):
    """
    Computes a hash based on the source text of the class's methods.
    """
    try:
        # 1. Entire class source code
        source = inspect.getsource(cls)
        
        # 2. Cleanup for more stability: removing comments, empty lines

        source = re.sub(r'#.*', '', source) 
        source = "\n".join([line.strip() for line in source.splitlines() if line.strip()])
        
        # 3. Hashing
        return hashlib.sha256(source.encode('utf-8')).hexdigest()
    
    except (OSError, TypeError):
            return "Source non disponible"



def get_ultra_integrity_hash(cls):
    """
    Calculates a hash based on bytecode AND constants (fixed values) 
    methods defined locally in the class.
    """
    method_hashes = []

    for name, attr in cls.__dict__.items():
        func = None
        if inspect.isfunction(attr):
            func = attr
        elif isinstance(attr, (staticmethod, classmethod)):
            func = attr.__func__

        if func and hasattr(func, "__code__"):
            code_obj = func.__code__
            
            # 1. bytecode
            bytecode = code_obj.co_code
            
            # 2. Constants (hardcoded values: strings, int, etc.) 
            # # We convert to string to be able to hash it easily
            consts = str(code_obj.co_consts).encode('utf-8')
            
            # We combine the name, bytecode and constants
            signature = f"{name}:".encode('utf-8') + bytecode + consts
            method_hashes.append(hashlib.sha256(signature).hexdigest())

    if not method_hashes:
        return None

    method_hashes.sort()
    final_payload = "".join(method_hashes).encode('utf-8')
    return hashlib.sha256(final_payload).hexdigest()



####### Yet another new version of Hash ############

# Hash independent of python version
# broken down into small modules
# - initial source code
# - living object
# - watchl#ist
# dependencies used
# With module source browsing
# bytecodes deleted

# ---------- Basic functions ----------

def hash_fonction(func: callable) -> bytes:
    """
    Hash robuste d'une fonction ou méthode.
    """
    h = hashlib.sha256()

    # Source if available
    try:
        src = inspect.getsource(func)
        h.update(src.encode("utf-8"))
    except (OSError, IOError):
        pass

    """code = func.__code__
    h.update(code.co_code)
    h.update(repr(code.co_consts).encode("utf-8"))
    h.update(repr(code.co_names).encode("utf-8"))"""

    return h.digest()

def hash_fonction_new(func: callable) -> bytes: #WAS #hash_callable_live(func) -> bytes:
    h = hashlib.sha256()

    # Linked method case → retrieve the real function
    func = getattr(func, "__func__", func)

    # Pure Python function
    if hasattr(func, "__code__"):
        code = func.__code__

        h.update(code.co_code)
        h.update(repr(code.co_consts).encode())
        h.update(repr(code.co_names).encode())
        h.update(repr(code.co_varnames).encode())
        h.update(repr(code.co_freevars).encode())
        h.update(repr(code.co_cellvars).encode())
        h.update(str(code.co_argcount).encode())
        h.update(str(code.co_kwonlyargcount).encode())
        h.update(str(code.co_flags).encode())

        # localization runtime (IPython use it)
        h.update(code.co_filename.encode())
        h.update(str(code.co_firstlineno).encode())

    else:
        # builtin / C-extension
        h.update(repr(func).encode())

    return h.digest()


# ---------- First level functions / Fonctions de premier niveau ----------

def fonctions_premier_niveau(module: ModuleType) -> Iterable[Tuple[str, callable]]:
    for name, obj in vars(module).items():
        if inspect.isfunction(obj) and (obj.__module__ == module.__name__ or obj.__module__ == '__main__'):
            yield name, obj


# ---------- Classes ----------

def methodes_de_classe_old(cls) -> Iterable[Tuple[str, callable]]:
    """
    Returns methods defined directly within the class (not inherited).
    """
    for name, obj in cls.__dict__.items():
        # staticmethod / classmethod
        if isinstance(obj, (staticmethod, classmethod)):
            yield name, obj.__func__
        elif inspect.isfunction(obj):
            #print("name", name)
            yield name, obj

def methodes_de_classe(cls):
    """
    Returns methods defined directly within the class (not inherited, not imported).
    """
    for name, obj in cls.__dict__.items():

        # unwrap staticmethod / classmethod
        if isinstance(obj, (staticmethod, classmethod)):
            func = obj.__func__
        elif inspect.isfunction(obj):
            func = obj
        else:
            continue

        if not func.__qualname__.startswith(cls.__name__ + "."):
            continue

        yield name, func


def methodes_de_classe_plus(cls):
    """
    Return methods defined directly in the class (not inherited, not imported).
    """
    for name, obj in cls.__dict__.items():

        # 1. Extraire l'objet fonction réel
        if isinstance(obj, (staticmethod, classmethod)):
            func = obj.__func__
        elif inspect.isfunction(obj):
            func = obj
        else:
            continue

        #2. Eliminate functions coming from another module
        if func.__module__ != cls.__module__:
            continue

        #3. Eliminate non-lexically defined functions in the class
        if not func.__qualname__.startswith(cls.__name__ + "."):
            continue
        
        yield name, func


def hash_classe(cls) -> bytes:
    """
    Hash of a class based on its methods and its name.
    """
    h = hashlib.sha256()

    # Name + bases
    h.update(cls.__name__.encode("utf-8"))
    for base in cls.__bases__:
        h.update(base.__name__.encode("utf-8"))

    # Methods
    for name, method in sorted(methodes_de_classe(cls), key=lambda x: x[0]):
        h.update(name.encode("utf-8"))
        h.update(hash_fonction(method))
        #print(name, "-->", h.hexdigest())

    return h.digest()


def classes_du_module(module: ModuleType) -> Iterable[Tuple[str, type]]:
    for name, obj in vars(module).items():
        if inspect.isclass(obj) and obj.__module__ == module.__name__:
            yield name, obj


# ---------- Hash global du module ----------

def hash_module(module: ModuleType) -> str:
    h = hashlib.sha256()

    # Fonctions
    for name, func in sorted(fonctions_premier_niveau(module), key=lambda x: x[0]):
        h.update(b"F")
        h.update(name.encode("utf-8"))
        h.update(hash_fonction(func))
        #print(name, "-->", h.hexdigest())

    # Classes
    for name, cls in sorted(classes_du_module(module), key=lambda x: x[0]):
        h.update(b"C")
        h.update(name.encode("utf-8"))
        h.update(hash_classe(cls))

    return h.hexdigest()

def hash_methodes_vivantes(obj) -> str:
    h = hashlib.sha256()

    for name, func in sorted(methodes_vivantes_objet(obj)):
        h.update(b"M")
        h.update(name.encode())
        h.update(hash_fonction(func))
        
    return h.hexdigest()

## This works!

def methodes_vivantes_objet(obj):
    cls = obj.__class__
    module_name = cls.__module__

    for name in dir(obj):
        if name.startswith("__"):
            continue

        try:
            attr = getattr(obj, name)
        except Exception:
            continue

        if not callable(attr):
            continue

        # bound method → actual function
        func = getattr(attr, "__func__", attr)

        # 1. Exclude external imports
        if func.__module__ != module_name:
            continue

        #2. Exclude external inherited methods
        if not func.__qualname__.startswith(cls.__name__ + "."):
            continue

        yield name, func

def hash_classe_vivante(cls) -> bytes:
    h = hashlib.sha256()

    for name in dir(cls):
        if name.startswith("__"):
            continue

        try:
            attr = getattr(cls, name)
        except Exception:
            continue

        if not callable(attr):
            continue

        func = getattr(attr, "__func__", attr)

        if func.__module__ != cls.__module__:
            continue

        if not func.__qualname__.startswith(cls.__name__ + "."):
            continue

        h.update(name.encode())
        h.update(hash_fonction(func))

    return h.digest()

def hash_dependances_modules(obj, modules_cibles) -> bytes:
    """
    Hash of global functions in target_modules used by class methods.

    obj: class whose graph we want to secure
    target_modules: list of module names to include (ex: ["main", "utils"])
    """
    
    cls = obj.__class__
    module_name = cls.__module__
    package = obj.__module__.split('.', 1)[0]
    
    h = hashlib.sha256()
    # extract dependencies used by class methods
    dependances = set()
    for name, func in methodes_vivantes_objet(obj):
        dependances |= set(func.__code__.co_names)
    #print(dependances)
    # browse targeted modules only
    for module in modules_cibles:

        for name in sorted(dependances):
            if not hasattr(module, name):
                continue
            obj = getattr(module, name)
            #print("pre-test", h.hexdigest())
            # ne traiter que les fonctions Python
            if isinstance(obj, (types.FunctionType, types.MethodType)):
                if obj.__module__ != module.__name__:
                    continue
                #h.update(name.encode())
                #h.update(hash_methodes_vivantes(obj).encode())
                h.update(hash_fonction(obj))
                #print("dependances:", name, hash_fonction(obj).hex() )
                #print("  -->  ", h.hexdigest())
            else:
                pass
                # if necessary, we can also hash other objects, for example classes or constants
                #h.update(name.encode())
                #h.update(repr(obj).encode())
     
    return h.hexdigest()


# --------- watchlist --------------------

def stable_value(val):
    if val is None or isinstance(val, (int, float, bool, str)):
        return repr(val)
    if isinstance(val, (list, tuple)):
        return "[" + ",".join(stable_value(v) for v in val) + "]"
    if isinstance(val, dict):
        return "{" + ",".join(
            f"{stable_value(k)}:{stable_value(v)}"
            for k, v in sorted(val.items(), key=lambda x: repr(x[0]))
        ) + "}"
    return f"<UNHASHABLE:{type(val).__name__}>"


def hash_watchlist(obj, WATCHLIST=[]):
    cfg_parts = []
    for name in WATCHLIST:
        if hasattr(obj, name):
            val_str = stable_value(getattr(obj, name))
            cfg_parts.append(f"{name}:{val_str}")
    cfg_parts.sort()
    payload = "|".join(cfg_parts)
    return hashlib.sha256(payload.encode()).hexdigest()

def get_big_integrity_hash(obj, modules=[], WATCHLIST=[]):
    """
    Returns a dict with: 
    - "source_hash": modules_hash, # Sources 
    - "watchlist_hash": watchlist_hash, # monitored parameters 
    - "live_object":living_object, # living object methods -- identifies monkey patching on the object 
    - "dependencies": dependencies, # the living methods of the modules used by the current object 
    - "full_hash": full_hash
    """
    
    modules_hash = []
    package = obj.__module__.split('.', 1)[0]
    modules = [sys.modules[package+"."+mod] for mod in modules]
    for module in modules:
        mh = hash_module(module)
        modules_hash.append(mh)
    
    watchlist_hash = hash_watchlist(obj, WATCHLIST)
    living_object = hash_methodes_vivantes(obj) 
    dependances = hash_dependances_modules(obj, modules)
    
    payload_parts = modules_hash.copy()
    payload_parts.append(watchlist_hash)
    payload_parts.append(living_object)
    payload_parts.append(dependances)
    
    # Combinaison
    payload = "|".join(payload_parts)
    full_hash = hashlib.sha256(payload.encode()).hexdigest()

    return {
        "source_hash": modules_hash,
        "watchlist_hash": watchlist_hash,
        "live_object":living_object,
        "dependances":dependances,
        "full_hash": full_hash
    }

def get_full_object_hash(obj, modules=[], WATCHLIST=[]):
    """
    Returns a full_hash, combining all hashes
    - "full_hash": full_hash
    """
    
    modules_hash = []
    package = obj.__module__.split('.', 1)[0]
    modules = [sys.modules[package+"."+mod] for mod in modules]
    """for module in modules:
        mh = hash_module(module)
        modules_hash.append(mh)"""
    
    watchlist_hash = hash_watchlist(obj, WATCHLIST)
    living_object = hash_methodes_vivantes(obj) 
    #dependances = hash_dependances_modules(obj, modules)
    
    payload_parts = []
    #payload_parts = modules_hash.copy()
    payload_parts.append(watchlist_hash)
    payload_parts.append(living_object)
    #payload_parts.append(dependances)
    
    # Combinaison
    payload = "|".join(payload_parts)
    full_hash = hashlib.sha256(payload.encode()).hexdigest()

    return full_hash

# examples:
# get_big_integrity_hash(quiz, modules=["main", "utils"])
# get_full_object_hash(quiz_dev, modules=["main", "utils"], WATCHLIST=['retries'])


def prep(n, quiz_id, quizfile, internetOK=False, p=None):
    if p is None: p=n 
    if n > 0:
        h = prep(n - 1, quiz_id, quizfile, internetOK, p)
    else:
        stack = inspect.stack() 
        context = [frame.function for frame in stack[2:7]]
        nc = None
        frame = inspect.stack()[p+2].frame

        if 'self' in frame.f_locals:
            nc = frame.f_locals['self'].__class__.__name__
        elif 'cls' in frame.f_locals:
            nc = frame.f_locals['cls'].__name__
        context.extend([nc, quizfile])
        while len(context) < 6: context.append("none")
        context.extend([internetOK, quiz_id])

        fingerprint = "-".join(context).encode()
        hash_digest = hashlib.sha256(fingerprint).digest()
        h = base64.urlsafe_b64encode(hash_digest)
    return h


def is_encrypted(s):
    from cryptography.fernet import Fernet, InvalidToken
    h = b'zzFJ0WBRXuFC1qJOFGxeqt3NUNcFR9vdZqFkCry-DYw='
    f = Fernet(h)
    try:
        dec = f.decrypt(s).decode('utf-8')
        return True
    except: # InvalidToken:
        return False

def calculate_quiz_score(quiz_type, user_answers, propositions, question=None, weights=None, constraints=None, return_details=False):
    """ 
    constraints: List of dicts ex: [{"indexes": (0, 1), "type": "XOR", "malus": 2}] 
    - XOR (Exclusion) A and B must be different 
    - IMPLY (Implication) If A is TRUE then B is TRUE 
    - SAME (Coherence) A and B are equivalent (same value) 
    - IMPLYFALSE: If A is TRUE, then B MUST be FALSE 
    """ 
    # Reference matrix (If nothing is defined in the proposal) and if 
    # another reference matrix is not passed as an argument 
    # Format: (User_Response, Expected)
    
    # Precaution - Change of key name in new YAML structure. Check and rename if old version
    for prop in propositions: 
        if "reponse" in prop:
            prop["answer"] = prop.pop("reponse")
        if "bonus" in prop:
            prop["correctAnswerPoints"] = prop.pop("bonus")
        if "malus" in prop:
            prop["incorrectAnswerPoints"] = prop.pop("malus")
    if quiz_type == "qcm": quiz_type = "mcq"
    if quiz_type == "qcm-template": quiz_type = "mcq-template"

    # Weights
    if weights is None: 
            weights = {
                (True, True):   1.0,  # True Positive
                (True, False): -1.0,  # False Positive
                (False, True):  0.0,  # False Negative (forgotten)
                (False, False): 0.0   # True Negative
            }


    TYPE_MAP = {
        "int": int,
        "bool": lambda s: s.lower() == "true" if isinstance(s, str) else s,
        "float": float,
               }
    
    score = 0.0
    total_possible = 0.0
    marks = {}

    if not isinstance(user_answers, dict): 
        print(_("❌ Error : user_answers must be a dictionary."))

    # Correction in the case of a template
    if quiz_type in ['numeric-template', 'mcq-template']:
        
        context = user_answers.get('context', {})
        if question is None:  # If a question was provided, try to format it
            question = question.format(**context)

        for p in propositions:
            pexpect =  p["expected"]
            ptype = p.get("type", bool if quiz_type == "mcq" else float)
            ptype = TYPE_MAP.get(ptype, ptype)
            if "modules" in context:  #we import the modules necessary to calculate the answer - HOT
                toexec = ""
                for k,v in context["modules"].items():
                    toexec += f"import {v} as {k}\n"
                toexec += "result="+pexpect
                exec(toexec, context)
                p["expected"] = ptype(context["result"])
            else:    
                p["expected"] = ptype(eval(pexpect,{},context)) if isinstance(pexpect, str) else pexpect
            p['proposition'] = p['proposition'].format(**context)
            if quiz_type == "mcq-template":
                if 'weights' in p.keys(): #Ensure that weights is used even if residuals correctAnswerPoints and incorrectAnswerPoints are present
                    p.pop('correctAnswerPoints', 0) # For mcq-template we use the grading matrix
                    p.pop('incorrectAnswerPoints', 0) # These should not exist, but in case of...
        quiz_type = quiz_type.split('-')[0]
        user_answers.pop("context", None)

        
    #for answer, prop in zip(user_answers.values(), propositions):
    for prop in propositions:
        answer = user_answers.get(prop['label'], None)
        if answer is None:
            continue
        expected = prop.get("expected", None)
        if 'weights' in prop.keys(): 
            pweights = prop['weights'] 
            prop_weights = {  # Because the tuple is not hashable and stored as a string
                  (True, True): pweights.get("(True, True)", 1.0),
                  (True, False): pweights.get("(True, False)", -1.0),
                  (False, True): pweights.get("(False, True)", 0.0),
                  (False, False): pweights.get("(False, False)", 0.0)
                }
        else:
            prop_weights = weights # If not stored in the proposal, use default weights


        # default was False
        if expected is None: 
            print(_("❌ Error : expected value is missing"))
            details = {
                "score": 0.0,
                "total_possible": 1.0,
                "propositions": propositions,
                "marks": {},
                "violations": {},
            }
            if return_details: return 0.0, 1.0, details
            return 0.0, 1.0 #No solution known in proposition // This shoud not happen
        user_val = bool(answer)
        case = (user_val, expected)

        
        if quiz_type in ["mcq", "mcq-template"]:
            #1. Calculation of the theoretical total
            total_possible += prop.get("correctAnswerPoints", prop_weights[(True, True)]) if expected \
                   else prop.get("correctAnswerPoints", prop_weights[(False, False)])
            
            #2. Calculation of the score for this proposition
            if user_val == expected:
                # Correct Case (TP ou TN)
                val = prop.get("correctAnswerPoints", prop_weights[case])
                score += val
            else:
                # Incorrect Case (FP or FN)
                val = prop.get("incorrectAnswerPoints", prop_weights[case])              
                # Add the penalty (shall be negative)
                score += val
            marks[prop['label']] = val

        elif quiz_type in ["numeric", "numeric-template"]:
            pexpected = float(prop.get("expected", 0))
            correctAnswerPoints = prop.get("correctAnswerPoints", 1)
            total_possible += correctAnswerPoints
            diff = abs(answer - pexpected)
            tol = max(prop.get("tolerance_abs", 0), 
                      prop.get("tolerance", 0.01) * abs(pexpected)) 
            val= correctAnswerPoints if diff <= tol else prop.get("incorrectAnswerPoints", 0)
            score += val
            marks[prop['label']] = val

    # tips
    nb_tips, tips_penalty = user_answers.get('tips', (0,0.5))
    score = score - nb_tips*abs(tips_penalty) #score minus penalty for using tips

    # contraints
    violations = {}
    if quiz_type == "mcq" and constraints:
        for rule in constraints:
            try:
                idx1, idx2 = rule["indexes"]
                malus = rule.get("malus", 1)
                ans1, ans2 = bool(user_answers[idx1]), bool(user_answers[idx2])
            except:
                continue

            violation = False
            r_type = rule.get("type", "XOR").upper()

            if r_type == "XOR": #The two cannot be identical
                if not (ans1 != ans2) :
                    violation = True
                    violations["XOR"] = {'indexes': (idx1, idx2), 'malus': malus}
                    #print(f"violation XOR entre {idx1} et {idx2}")
            elif r_type == "IMPLY": # If 1 is TRUE, then 2 MUST be TRUE (otherwise contradiction)
                if ans1 and not ans2:
                    violation = True
                    violations["IMPLY"] = {'indexes': (idx1, idx2), 'malus': malus}
                    #print(f"violation IMPLY entre {idx1} et {idx2}")
            elif r_type == "IMPLYFALSE": # If 1 is TRUE, then 2 MUST be FALSE (otherwise contradiction)
                if ans1: 
                    if ans2:
                        violation = True
                    violations["IMPLYFALSE"] = {'indexes': (idx1, idx2), 'malus': malus}
                    #print(f"violation IMPLY entre {idx1} et {idx2}")
            elif r_type == "SAME": # Must have the same value
                if ans1 != ans2:
                    violation = True
                    violations["SAME"] = {'indexes': (idx1, idx2), 'malus': malus}
                    #print(f"violation SAME between {idx1} and {idx2}")

            if violation:
                # We subtract the contradiction malus
                score -= abs(rule.get("malus", 1))


    if return_details:
        details = {
            "question": question, # current question (with variables replaced)
            "propositions": propositions, # list of propositions (with variables replaced)
            "marks": marks,    # {label: val}
            "violations": violations,  #{'indexes': (idx1, idx2), 'malus': malus}
        }
        return score, total_possible, details

    return score, total_possible



def get_package_directory(package_name):
    """ Returns the directory containing the package whose name is given.

    Settings
    ----------
    package_name: str
        Package name

    Returns
    -------
    Path
        Package folder

    Raises
    -------
    ImportError
        If the package is not available.

    # Example of use
    package_dir = get_package_directory("labquiz")
    print(package_dir)  
    """
    import importlib.util
    spec = importlib.util.find_spec(package_name)
    if spec is None:
        raise ImportError(f"Package {package_name} is unavailable.")
    return Path(spec.origin).parent

def get_package_hash(package_name):
    """ Returns the hash of the package whose name is passed.
    Settings
    ----------
    package_name: str
        Package name

    Returns
    -------
    str
        Package hash (or None if the package has no hash)

    Raises
    -------
    ImportError
        If the package is not available.

    Notes
    -----
    The hash is stored in the Keywords field of the METADATA file
    of the package. It starts with "hash:".

    Example of use
    ---------------------
    package_hash = get_package_hash("labquiz")
    print(package_hash)
    """
    from importlib.metadata import metadata
    meta = metadata(package_name)
    #print(meta)
    keywords = meta.get_all('Keywords', [])
    # We are looking for the element that begins with "hash:"
    kz = keywords[0]
    for k in kz.split(','):
        if k.startswith("hash:"):
            return k.split(":", 1)[1]
    return None

def package_hash(package_dir, includeOnly=None, exclude=None, algo="sha256"):
    """
    Compute the hash of a package.

    Parameters
    ----------
    package_dir : Path or str
        Path to the package directory.
    includeOnly : set or list, optional
        List of ONLY file names to include in the hash computation.
    exclude : set or list, optional
        List of file names or directory names to exclude from the hash computation.
    algo : str, optional
        Hash algorithm to use (default is 'sha256').

    Returns
    -------
    tuple
        A tuple containing the hash as a string and the list of file paths that were used to compute the hash.
    """
    
    package_dir = Path(package_dir) if isinstance(package_dir, str) else package_dir
    h = hashlib.new(algo)
    exclude = exclude or set()

    if includeOnly is not None:
        files = sorted(
            p for p in package_dir.rglob("*")
            if p.is_file() and p.name in includeOnly
            )
    else:
        files = sorted(
            p for p in package_dir.rglob("*")
            if p.is_file() and p.name not in exclude and not any(ex in p.parts for ex in exclude)
        )

    for path in files:
        h.update(path.read_bytes())

    return h.hexdigest(), files

def check_installed_package_integrity(silentStart=False):
    from importlib.metadata import version, PackageNotFoundError
    import importlib.util
    
    spec = importlib.util.find_spec("labquiz")
    if spec is None:
        print(_("⚠️ LabQuiz is not installed!"))
        return 

    PACKAGE_NAME = __package__.split(".", 1)[0]
    try:
        __version__ = version(PACKAGE_NAME)
    except PackageNotFoundError:
        try:
            __version__  =  version("labquiz") + " (dev)"
        except PackageNotFoundError:
            return "non installé"
        
    EXCLUDE = {"putils.py", "__pycache__", ".ipynb_checkpoints", ".DS_Store"}
    INCLUDEONLY = {"__init__.py", "i18n.py", "main.py", "utils.py"}
    labdir = get_package_directory("labquiz")
    installed_hash, f = package_hash(labdir, includeOnly=INCLUDEONLY, exclude=EXCLUDE)
    recorded_hash = get_package_hash("labquiz")
    if installed_hash != recorded_hash:
        print(_("⚠️ Package hash different than expected -- this is recorded"),""" 
              Installed: {installed_hash} 
              Expected: {recorded_hash}""".format(installed_hash=installed_hash, recorded_hash=recorded_hash))
        return False
    if not silentStart: print(f"LabQuiz, {PACKAGE_NAME} version {__version__}")
    return True
#_ = check_installed_package_integrity()

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _fernet_key_from_password(password: str) -> bytes:
    return base64.urlsafe_b64encode(
        hashlib.sha256(password.encode()).digest()
    )

def compute_local_hash(base_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(base_dir.rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()

