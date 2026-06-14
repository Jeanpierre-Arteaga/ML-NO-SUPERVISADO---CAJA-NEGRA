# -*- coding: utf-8 -*-
"""
app_reduccion_gui.py
====================
INTERFAZ GRÁFICA PROFESIONAL (Tkinter/ttk) del proyecto de APRENDIZAJE NO
SUPERVISADO de CAJA NEGRA — REDUCCIÓN DE DIMENSIONALIDAD en salud.

Dos modelos de caja negra: AUTOENCODER (red neuronal) y UMAP.

Características de interfaz (paleta turquesa/violeta para distinguirla del
proyecto de caja blanca):
  * Tema ttk 'clam' personalizado, cabecera, tarjetas, tipografía jerárquica.
  * Botón único "▶ EJECUTAR TODO EL PIPELINE" (hilo + barra de progreso).
  * Gráficos Matplotlib embebidos; métricas en tablas ttk.Treeview.
  * Pestaña de COMPARACIÓN (tabla + barras + veredicto).
  * Pestaña de PROYECCIÓN de una nueva muestra al espacio reducido.

Ejecución
---------
Coloca este archivo junto a `reduccion_core.py`.
    pip install scikit-learn umap-learn pandas matplotlib
    python app_reduccion_gui.py
"""

import os
import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import reduccion_core as rc


# ===========================================================================
# PALETA (turquesa / violeta) Y TIPOGRAFÍA
# ===========================================================================
PRIMARY      = "#0D9488"   # turquesa
PRIMARY_DARK = "#0F766E"
ACCENT       = "#7C3AED"   # violeta (2º modelo)
SUCCESS      = "#16A34A"
DANGER       = "#DC2626"
BG           = "#E9F1EF"
CARD         = "#FFFFFF"
TEXT         = "#0F172A"
MUTED        = "#5B6B73"
BORDER       = "#CADED9"

FONT_FAMILY = "Segoe UI"
F_TITLE = (FONT_FAMILY, 17, "bold")
F_SUB   = (FONT_FAMILY, 10)
F_CARD  = (FONT_FAMILY, 12, "bold")
F_BODY  = (FONT_FAMILY, 10)
F_SMALL = (FONT_FAMILY, 9)
F_BTN   = (FONT_FAMILY, 11, "bold")
F_RUN   = (FONT_FAMILY, 13, "bold")
F_MONO  = ("Consolas", 9)


class AppReduccion(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Reducción de Dimensionalidad (Caja Negra) — Salud")
        self.geometry("1240x840")
        self.configure(bg=BG)
        self.minsize(1100, 720)

        # ---- estado ----
        self.df = self.X = self.preprocesador = None
        self.num_cols, self.cat_cols, self.etiqueta = [], [], None
        self.X_train = self.X_test = None
        self.idx_train = self.idx_test = self.ref = None
        self.best_ae = self.best_um = None
        self.res_ae = self.res_um = None
        self.ae_final = self.um_final = None
        self.m_test_ae = self.m_test_um = None
        self.emb_train_ae = self.emb_train_um = None
        self.pred_entries = {}

        self._setup_style()
        self._build_header()
        self._build_runbar()
        self._build_notebook()

    # ------------------------------------------------------------- estilo
    def _setup_style(self):
        st = ttk.Style(self); st.theme_use("clam")
        st.configure("TFrame", background=BG)
        st.configure("Card.TFrame", background=CARD)
        st.configure("Header.TFrame", background=PRIMARY_DARK)
        st.configure("TLabel", background=BG, foreground=TEXT, font=F_BODY)
        st.configure("Card.TLabel", background=CARD, foreground=TEXT, font=F_BODY)
        st.configure("CardTitle.TLabel", background=CARD, foreground=PRIMARY_DARK, font=F_CARD)
        st.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=F_SMALL)
        st.configure("HeaderTitle.TLabel", background=PRIMARY_DARK, foreground="white", font=F_TITLE)
        st.configure("HeaderSub.TLabel", background=PRIMARY_DARK, foreground="#CFFAF3", font=F_SUB)
        st.configure("Status.TLabel", background=CARD, foreground=PRIMARY_DARK, font=(FONT_FAMILY, 10, "bold"))
        st.configure("Interp.TLabel", background=CARD, foreground=TEXT, font=F_BODY)

        st.configure("TButton", font=F_BODY, padding=6)
        st.configure("Run.TButton", font=F_RUN, foreground="white", background=SUCCESS, padding=(18, 12), borderwidth=0)
        st.map("Run.TButton", background=[("active", "#15803D"), ("disabled", "#9CA3AF")])
        st.configure("Step.TButton", font=F_BTN, foreground="white", background=PRIMARY, padding=(10, 7), borderwidth=0)
        st.map("Step.TButton", background=[("active", PRIMARY_DARK)])
        st.configure("Ghost.TButton", font=F_BODY, foreground=PRIMARY_DARK, background=CARD, padding=(8, 6))
        st.map("Ghost.TButton", background=[("active", BG)])

        st.configure("TNotebook", background=BG, borderwidth=0, tabmargins=8)
        st.configure("TNotebook.Tab", font=(FONT_FAMILY, 10, "bold"), padding=(16, 9),
                     background="#D3E4E0", foreground=MUTED)
        st.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", PRIMARY_DARK)])

        st.configure("Treeview", font=F_BODY, rowheight=27, background=CARD,
                     fieldbackground=CARD, foreground=TEXT, borderwidth=0)
        st.configure("Treeview.Heading", font=(FONT_FAMILY, 10, "bold"),
                     background=PRIMARY, foreground="white", relief="flat", padding=6)
        st.map("Treeview.Heading", background=[("active", PRIMARY_DARK)])
        st.map("Treeview", background=[("selected", "#B7E6DE")], foreground=[("selected", TEXT)])

        st.configure("Run.Horizontal.TProgressbar", troughcolor="#D3E4E0",
                     background=SUCCESS, thickness=18, borderwidth=0)
        st.configure("ChipAE.TLabel", background=PRIMARY, foreground="white",
                     font=(FONT_FAMILY, 12, "bold"), padding=(12, 8))
        st.configure("ChipUM.TLabel", background=ACCENT, foreground="white",
                     font=(FONT_FAMILY, 12, "bold"), padding=(12, 8))

    # ------------------------------------------------------------- cabecera
    def _build_header(self):
        h = ttk.Frame(self, style="Header.TFrame"); h.pack(fill="x")
        inner = ttk.Frame(h, style="Header.TFrame"); inner.pack(fill="x", padx=22, pady=14)
        ttk.Label(inner, text="🧬  Reducción de Dimensionalidad — Aprendizaje No Supervisado (Caja Negra)",
                  style="HeaderTitle.TLabel").pack(anchor="w")
        ttk.Label(inner, text="Modelos de caja negra: Autoencoder vs. UMAP  ·  grid search manual + "
                  "validación cruzada por submuestreo  ·  métricas: trustworthiness y error de reconstrucción",
                  style="HeaderSub.TLabel").pack(anchor="w", pady=(2, 0))

    # ------------------------------------------------------ barra ejecución
    def _build_runbar(self):
        card = ttk.Frame(self, style="Card.TFrame"); card.pack(fill="x", padx=14, pady=(12, 0))
        card.configure(padding=14)
        izq = ttk.Frame(card, style="Card.TFrame"); izq.pack(side="left", fill="x", expand=True)
        ttk.Button(izq, text="▶  EJECUTAR TODO EL PIPELINE", style="Run.TButton",
                   command=self.on_run_all).pack(side="left")
        self.btn_run = izq.winfo_children()[-1]
        ttk.Button(izq, text="📂  Cargar CSV", style="Step.TButton",
                   command=self.on_cargar).pack(side="left", padx=(12, 0))
        ttk.Button(izq, text="💾  Exportar figuras", style="Ghost.TButton",
                   command=lambda: self._async(self._exportar_figuras,
                                               "Exportando figuras…")).pack(side="left", padx=(8, 0))
        der = ttk.Frame(card, style="Card.TFrame"); der.pack(side="right", fill="x", expand=True)
        self.lbl_status = ttk.Label(der, text="Listo. Carga un CSV o pulsa «Ejecutar todo». "
                                    "(El pipeline tarda ~1 min: UMAP compila al arrancar.)",
                                    style="Status.TLabel")
        self.lbl_status.pack(anchor="e")
        self.progress = ttk.Progressbar(der, style="Run.Horizontal.TProgressbar",
                                        mode="determinate", length=420, maximum=100)
        self.progress.pack(anchor="e", pady=(6, 0))

    def _build_notebook(self):
        self.nb = ttk.Notebook(self); self.nb.pack(fill="both", expand=True, padx=14, pady=12)
        self._tab_datos(); self._tab_eda(); self._tab_dim(); self._tab_grid()
        self._tab_comp(); self._tab_proj(); self._tab_visual()

    # ----------------------------------------------------- utilidades hilo
    def _ui(self, fn): self.after(0, fn)

    def _progress(self, valor, texto):
        def upd():
            self.progress["value"] = valor
            self.lbl_status.config(text=texto)
        self._ui(upd)

    def _card(self, parent, titulo=None, subtitulo=None):
        c = ttk.Frame(parent, style="Card.TFrame"); c.configure(padding=14)
        if titulo: ttk.Label(c, text=titulo, style="CardTitle.TLabel").pack(anchor="w")
        if subtitulo: ttk.Label(c, text=subtitulo, style="Muted.TLabel").pack(anchor="w", pady=(0, 6))
        return c

    def _nueva_figura(self, parent, figsize=(9, 4.0)):
        fig = Figure(figsize=figsize, dpi=100, facecolor=CARD)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.get_tk_widget().configure(bg=CARD, highlightthickness=0)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return fig, canvas

    @staticmethod
    def _estilo_ejes(ax, titulo="", xlabel="", ylabel=""):
        ax.set_facecolor("#FBFEFD")
        ax.set_title(titulo, fontsize=11, fontweight="bold", color=TEXT)
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
        ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
        ax.grid(alpha=0.25, linewidth=0.8)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(BORDER)
        ax.tick_params(colors=MUTED, labelsize=8)

    def _tabla(self, parent, columnas, height=6):
        cont = ttk.Frame(parent, style="Card.TFrame"); cont.pack(fill="both", expand=True)
        tv = ttk.Treeview(cont, columns=columnas, show="headings", height=height)
        for c in columnas:
            tv.heading(c, text=c); tv.column(c, anchor="center", width=120, stretch=True)
        vsb = ttk.Scrollbar(cont, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=vsb.set)
        tv.pack(side="left", fill="both", expand=True); vsb.pack(side="right", fill="y")
        return tv

    # ================================================================ TAB 1
    def _tab_datos(self):
        tab = ttk.Frame(self.nb); self.nb.add(tab, text="1 · Datos")
        top = self._card(tab, "Carga del dataset",
                         "Descarga el CSV de Kaggle y cárgalo (la ruta se elige con el explorador).")
        top.pack(fill="x", padx=10, pady=(10, 6))
        fila = ttk.Frame(top, style="Card.TFrame"); fila.pack(fill="x")
        ttk.Button(fila, text="📂 Cargar CSV…", style="Step.TButton", command=self.on_cargar).pack(side="left")
        self.lbl_archivo = ttk.Label(fila, text="(sin archivo)", style="Muted.TLabel"); self.lbl_archivo.pack(side="left", padx=12)

        prev = self._card(tab, "Vista previa"); prev.pack(fill="both", expand=True, padx=10, pady=6)
        cont = ttk.Frame(prev, style="Card.TFrame"); cont.pack(fill="both", expand=True)
        self.tree_prev = ttk.Treeview(cont, show="headings", height=7)
        vsb = ttk.Scrollbar(cont, orient="vertical", command=self.tree_prev.yview)
        hsb = ttk.Scrollbar(cont, orient="horizontal", command=self.tree_prev.xview)
        self.tree_prev.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree_prev.grid(row=0, column=0, sticky="nsew"); vsb.grid(row=0, column=1, sticky="ns"); hsb.grid(row=1, column=0, sticky="ew")
        cont.rowconfigure(0, weight=1); cont.columnconfigure(0, weight=1)

        cfg = self._card(tab, "Preprocesamiento y división"); cfg.pack(fill="x", padx=10, pady=6)
        g = ttk.Frame(cfg, style="Card.TFrame"); g.pack(fill="x")
        ttk.Label(g, text="Etiqueta de referencia (NO se entrena; solo para colorear/interpretar):",
                  style="Card.TLabel").grid(row=0, column=0, sticky="w", pady=4)
        self.cmb_etiqueta = ttk.Combobox(g, state="readonly", width=24); self.cmb_etiqueta.grid(row=0, column=1, sticky="w", padx=8)
        ttk.Label(g, text="Tamaño de prueba:", style="Card.TLabel").grid(row=0, column=2, sticky="w", padx=(20, 0))
        self.var_test = tk.DoubleVar(value=0.20)
        ttk.Spinbox(g, from_=0.10, to=0.40, increment=0.05, width=6, textvariable=self.var_test).grid(row=0, column=3, padx=8)
        ttk.Button(g, text="Preprocesar + dividir 80/20", style="Ghost.TButton",
                   command=lambda: self._async(self._step_preprocesar, "Preprocesando…")).grid(row=1, column=0, columnspan=2, sticky="w", pady=8)
        self.txt_pre = tk.Text(cfg, height=6, wrap="word", font=F_MONO, bg="#F6FAF9", fg=TEXT,
                               relief="flat", padx=10, pady=8, highlightthickness=1, highlightbackground=BORDER)
        self.txt_pre.pack(fill="both", expand=True, pady=(6, 0))

    # ================================================================ TAB 2 (EDA)
    def _tab_eda(self):
        tab = ttk.Frame(self.nb); self.nb.add(tab, text="2 · Exploración (EDA)")
        card = self._card(tab, "Análisis exploratorio de datos",
                         "Inspecciona los datos antes de reducir: distribuciones, correlaciones, "
                         "outliers y varianza explicada por PCA (cuántas dimensiones hacen falta).")
        card.pack(fill="both", expand=True, padx=10, pady=10)
        bar = ttk.Frame(card, style="Card.TFrame"); bar.pack(fill="x")
        ttk.Button(bar, text="Distribuciones", style="Ghost.TButton",
                   command=lambda: self._async(lambda: self._step_eda("hist"),
                                               "Distribuciones…")).pack(side="left", pady=(0, 6))
        ttk.Button(bar, text="Correlaciones", style="Ghost.TButton",
                   command=lambda: self._async(lambda: self._step_eda("corr"),
                                               "Correlaciones…")).pack(side="left", padx=8, pady=(0, 6))
        ttk.Button(bar, text="Outliers (boxplots)", style="Ghost.TButton",
                   command=lambda: self._async(lambda: self._step_eda("box"),
                                               "Outliers…")).pack(side="left", pady=(0, 6))
        ttk.Button(bar, text="Varianza PCA (scree)", style="Ghost.TButton",
                   command=lambda: self._async(lambda: self._step_eda("pca"),
                                               "Varianza PCA…")).pack(side="left", padx=8, pady=(0, 6))
        self.fig_eda, self.cv_eda = self._nueva_figura(card, figsize=(9, 4.3))

    def _step_eda(self, tipo):
        if self.df is None:
            raise RuntimeError("Carga un CSV primero (pestaña 1).")
        info = rc.identificar_columnas(self.df)
        et = self.cmb_etiqueta.get()
        etq = None if et in ("", "(ninguna)") else et
        num = [c for c in info["numericas"] if c != etq]
        dfn = self.df[num]

        def dibujar():
            self.fig_eda.clear()
            if tipo == "corr":
                ax = self.fig_eda.add_subplot(1, 1, 1)
                corr = rc.matriz_correlacion(self.df, num).values
                im = ax.imshow(corr, cmap="PuOr", vmin=-1, vmax=1, aspect="auto")
                ax.set_xticks(range(len(num))); ax.set_xticklabels(num, rotation=90, fontsize=5)
                ax.set_yticks(range(len(num))); ax.set_yticklabels(num, fontsize=5)
                self.fig_eda.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.set_title("Mapa de correlaciones (Pearson)", fontsize=11, fontweight="bold", color=TEXT)
            elif tipo == "box":
                ax = self.fig_eda.add_subplot(1, 1, 1)
                bp = ax.boxplot([dfn[c].dropna() for c in num], labels=num, patch_artist=True)
                for caja in bp["boxes"]:
                    caja.set(facecolor=PRIMARY, alpha=0.5)
                ax.set_xticklabels(num, rotation=90, fontsize=5)
                self._estilo_ejes(ax, "Valores atípicos (boxplots)", "", "Valor")
            elif tipo == "pca":
                # Necesita datos escalados: usa train si existe, si no, escala aquí.
                if self.X_train is not None:
                    Xs = self.X_train
                else:
                    from sklearn.preprocessing import StandardScaler
                    Xs = StandardScaler().fit_transform(dfn.fillna(dfn.median()))
                ks, ratio, acum = rc.varianza_pca(Xs, n_componentes=min(15, len(num)))
                ax = self.fig_eda.add_subplot(1, 1, 1)
                ax.bar(ks, [r * 100 for r in ratio], color=PRIMARY, alpha=0.7, label="Individual")
                ax.plot(ks, [a * 100 for a in acum], "o-", color=ACCENT, lw=2, label="Acumulada")
                ax.axhline(90, ls="--", color=MUTED, lw=1)
                self._estilo_ejes(ax, "Varianza explicada por PCA (scree plot)",
                                  "Componente principal", "% varianza")
                ax.legend(fontsize=8)
            else:  # hist
                n = len(num); ncol = 5; nrow = int(np.ceil(n / ncol))
                for i, c in enumerate(num, 1):
                    ax = self.fig_eda.add_subplot(nrow, ncol, i)
                    ax.hist(dfn[c].dropna(), bins=18, color=PRIMARY, alpha=0.75)
                    ax.set_title(c, fontsize=6, color=TEXT)
                    ax.tick_params(labelsize=5, colors=MUTED)
                    for s in ("top", "right"): ax.spines[s].set_visible(False)
            self.fig_eda.tight_layout(); self.cv_eda.draw()
        self._ui(dibujar)

    # ================================================================ TAB 3
    def _tab_dim(self):
        tab = ttk.Frame(self.nb); self.nb.add(tab, text="3 · Dimensión latente")
        card = self._card(tab, "¿Cuántas dimensiones latentes? (autoencoder)",
                         "Trustworthiness (↑) y error de reconstrucción (↓) según el tamaño del cuello "
                         "de botella. Se busca el punto donde añadir dimensiones ya casi no mejora; "
                         "para visualizar se usa 2D.")
        card.pack(fill="both", expand=True, padx=10, pady=10)
        ttk.Button(card, text="Calcular curva de dimensión latente", style="Ghost.TButton",
                   command=lambda: self._async(self._step_dim, "Calculando dimensión latente…")).pack(anchor="w", pady=(0, 6))
        self.fig_dim, self.cv_dim = self._nueva_figura(card)

    # ================================================================ TAB 3
    def _tab_grid(self):
        tab = ttk.Frame(self.nb); self.nb.add(tab, text="4 · Grid Search + CV")
        card = self._card(tab, "Grid search manual con validación cruzada",
                         "Fuerza bruta sobre todas las combinaciones, evaluadas con métricas bajo "
                         "submuestreo (media ± desviación). La mejor fila de cada modelo va en verde.")
        card.pack(fill="both", expand=True, padx=10, pady=10)
        ttk.Button(card, text="Ejecutar grid search", style="Ghost.TButton",
                   command=lambda: self._async(self._step_grid, "Grid search + CV…")).pack(anchor="w", pady=(0, 6))
        ttk.Label(card, text="Autoencoder", style="CardTitle.TLabel").pack(anchor="w", pady=(6, 2))
        self.tree_ae = self._tabla(card, ("hidden", "activation", "alpha", "Trust(μ)", "Trust(σ)", "Cont(μ)", "MSE(μ)"), height=6)
        ttk.Label(card, text="UMAP", style="CardTitle.TLabel").pack(anchor="w", pady=(8, 2))
        self.tree_um = self._tabla(card, ("n_neighbors", "min_dist", "Trust(μ)", "Trust(σ)", "Cont(μ)"), height=5)
        self.tree_ae.tag_configure("best", background="#CCFBEF")
        self.tree_um.tag_configure("best", background="#EDE4FF")

    # ================================================================ TAB 4
    def _tab_comp(self):
        tab = ttk.Frame(self.nb); self.nb.add(tab, text="5 · Comparación de modelos")
        card = self._card(tab, "Autoencoder vs. UMAP",
                         "Tabla de métricas (CV y test 20%), gráfico comparativo y veredicto automático.")
        card.pack(fill="both", expand=True, padx=10, pady=10)
        self.tree_comp = self._tabla(card, ("Métrica", "Autoencoder", "UMAP", "Mejor"), height=6)
        self.tree_comp.tag_configure("ae", background="#CCFBEF")
        self.tree_comp.tag_configure("um", background="#EDE4FF")
        self.fig_comp, self.cv_comp = self._nueva_figura(card, figsize=(9, 3.0))
        ver = self._card(card, "Veredicto"); ver.pack(fill="x", pady=(6, 0))
        self.txt_ver = tk.Text(ver, height=5, wrap="word", font=F_MONO, bg="#F6FAF9", fg=TEXT,
                               relief="flat", padx=10, pady=8, highlightthickness=1, highlightbackground=BORDER)
        self.txt_ver.pack(fill="both", expand=True, pady=(6, 0))

    # ================================================================ TAB 5
    def _tab_proj(self):
        tab = ttk.Frame(self.nb); self.nb.add(tab, text="6 · Proyección de muestra")
        card = self._card(tab, "Proyectar una nueva muestra al espacio reducido",
                         "Toma una fila del test (o edita los valores) y observa DÓNDE cae en el "
                         "mapa 2D de cada modelo. Es el uso natural de un reductor de dimensión: "
                         "ubicar la muestra en el mapa aprendido.")
        card.pack(fill="both", expand=True, padx=10, pady=10)
        cuerpo = ttk.Frame(card, style="Card.TFrame"); cuerpo.pack(fill="both", expand=True, pady=(6, 0))

        # IZQUIERDA: inputs (scrollable, porque hay muchas variables)
        izq = ttk.Frame(cuerpo, style="Card.TFrame"); izq.pack(side="left", fill="y", padx=(0, 14))
        ttk.Label(izq, text="Valores de la muestra", style="CardTitle.TLabel").pack(anchor="w")
        cont = ttk.Frame(izq, style="Card.TFrame"); cont.pack(fill="both", expand=True)
        self._canvas_in = tk.Canvas(cont, bg=CARD, highlightthickness=0, width=330, height=360)
        vsb = ttk.Scrollbar(cont, orient="vertical", command=self._canvas_in.yview)
        self.frm_inputs = ttk.Frame(self._canvas_in, style="Card.TFrame")
        self.frm_inputs.bind("<Configure>", lambda e: self._canvas_in.configure(scrollregion=self._canvas_in.bbox("all")))
        self._canvas_in.create_window((0, 0), window=self.frm_inputs, anchor="nw")
        self._canvas_in.configure(yscrollcommand=vsb.set)
        self._canvas_in.pack(side="left", fill="both", expand=True); vsb.pack(side="right", fill="y")
        ttk.Label(self.frm_inputs, text="Ejecuta el pipeline para generar los campos.", style="Muted.TLabel").pack(anchor="w")
        barra = ttk.Frame(izq, style="Card.TFrame"); barra.pack(fill="x", pady=(8, 0))
        ttk.Button(barra, text="🎲 Fila aleatoria del test", style="Ghost.TButton", command=self._proj_fila_random).pack(side="left")
        ttk.Button(barra, text="🔎 Proyectar", style="Step.TButton", command=self._proyectar).pack(side="left", padx=8)

        # DERECHA: chips + figura con el punto proyectado
        der = ttk.Frame(cuerpo, style="Card.TFrame"); der.pack(side="left", fill="both", expand=True)
        chips = ttk.Frame(der, style="Card.TFrame"); chips.pack(fill="x")
        self.chip_ae = ttk.Label(chips, text="Autoencoder  →  —", style="ChipAE.TLabel"); self.chip_ae.pack(side="left")
        self.chip_um = ttk.Label(chips, text="UMAP  →  —", style="ChipUM.TLabel"); self.chip_um.pack(side="left", padx=(10, 0))
        self.lbl_proj = ttk.Label(der, text="", style="Interp.TLabel", wraplength=560, justify="left")
        self.lbl_proj.pack(anchor="w", pady=(8, 4))
        self.fig_proj, self.cv_proj = self._nueva_figura(der, figsize=(7.4, 3.4))

    # ================================================================ TAB 6
    def _tab_visual(self):
        tab = ttk.Frame(self.nb); self.nb.add(tab, text="7 · Visualizaciones")
        card = self._card(tab, "Mapas 2D de ambos modelos (coloreados por etiqueta de referencia)",
                         "La etiqueta solo colorea los puntos; NO se usó para entrenar. Una buena "
                         "reducción separa visualmente los grupos clínicos.")
        card.pack(fill="both", expand=True, padx=10, pady=10)
        bar = ttk.Frame(card, style="Card.TFrame"); bar.pack(fill="x")
        ttk.Button(bar, text="Mapas 2D (AE vs UMAP)", style="Ghost.TButton",
                   command=lambda: self._async(self._step_visual, "Dibujando proyecciones…")).pack(side="left", pady=(0, 6))
        ttk.Button(bar, text="Radar por clase", style="Ghost.TButton",
                   command=lambda: self._async(self._step_radar, "Radar…")).pack(side="left", padx=8, pady=(0, 6))

        # Zona inferior reservada: perfil por clase de referencia (no es perfil
        # de clúster; aquí no hay clústeres, se agrupa por la etiqueta conocida).
        inferior = ttk.Frame(card, style="Card.TFrame"); inferior.pack(side="bottom", fill="x", pady=(8, 0))
        ttk.Label(inferior, text="Perfil por clase de referencia (medias de variables originales)",
                  style="CardTitle.TLabel").pack(anchor="w", pady=(0, 2))
        cont = ttk.Frame(inferior, style="Card.TFrame"); cont.pack(fill="x")
        self.tree_perfil = ttk.Treeview(cont, columns=("placeholder",), show="headings", height=4)
        hsb = ttk.Scrollbar(cont, orient="horizontal", command=self.tree_perfil.xview)
        self.tree_perfil.configure(xscrollcommand=hsb.set)
        self.tree_perfil.pack(side="top", fill="x"); hsb.pack(side="top", fill="x")

        self.fig_vis, self.cv_vis = self._nueva_figura(card, figsize=(9, 3.6))

    # ======================================================================
    # CARGA Y PREPROCESAMIENTO
    # ======================================================================
    def on_cargar(self):
        ruta = filedialog.askopenfilename(title="Selecciona el CSV de Kaggle",
                                          filetypes=[("CSV", "*.csv"), ("Todos", "*.*")])
        if not ruta: return
        self.df = rc.cargar_datos(ruta)
        self.lbl_archivo.config(text=os.path.basename(ruta))
        self.tree_prev.delete(*self.tree_prev.get_children())
        self.tree_prev["columns"] = list(self.df.columns)
        for c in self.df.columns:
            self.tree_prev.heading(c, text=c); self.tree_prev.column(c, width=90, anchor="center")
        for _, fila in self.df.head(25).iterrows():
            self.tree_prev.insert("", "end", values=list(fila))
        info = rc.identificar_columnas(self.df)
        self.cmb_etiqueta["values"] = ["(ninguna)"] + list(self.df.columns)
        self.cmb_etiqueta.set(info["etiqueta_sugerida"] or "(ninguna)")
        self.lbl_status.config(text=f"Cargado: {self.df.shape[0]} filas × {self.df.shape[1]} columnas.")

    def _step_preprocesar(self):
        if self.df is None: raise RuntimeError("Carga un CSV primero.")
        et = self.cmb_etiqueta.get(); self.etiqueta = None if et in ("", "(ninguna)") else et
        info = rc.identificar_columnas(self.df)
        self.num_cols = [c for c in info["numericas"] if c != self.etiqueta]
        self.cat_cols = [c for c in info["categoricas"] if c != self.etiqueta]
        self.X = rc.preparar_X(self.df, self.num_cols, self.cat_cols)
        self.ref = self.df[self.etiqueta].values if self.etiqueta is not None else None
        idx = np.arange(len(self.df)); ts = float(self.var_test.get())
        estr = self.ref if self.ref is not None else None
        self.idx_train, self.idx_test = train_test_split(idx, test_size=ts, random_state=42, stratify=estr)
        self.preprocesador = rc.construir_preprocesador(self.num_cols, self.cat_cols)
        self.X_train = self.preprocesador.fit_transform(self.X.iloc[self.idx_train])
        self.X_test = self.preprocesador.transform(self.X.iloc[self.idx_test])
        msg = (f"PREPROCESAMIENTO OK\n"
               f"  Features numéricas: {len(self.num_cols)} | categóricas: {len(self.cat_cols)}\n"
               f"  Etiqueta de referencia: {self.etiqueta or '— (no hay)'}\n"
               f"  Imputación mediana/moda · Escalado z-score (fit SOLO en train, sin data leakage)\n"
               f"  División: {len(self.idx_train)} train / {len(self.idx_test)} test · "
               f"matriz train {self.X_train.shape}\n")
        self._ui(lambda: (self.txt_pre.delete("1.0", "end"), self.txt_pre.insert("1.0", msg)))

    # ======================================================================
    # ETAPAS
    # ======================================================================
    def _step_dim(self):
        if self.X_train is None: raise RuntimeError("Preprocesa primero (pestaña 1).")
        ds, tw, mse = rc.curva_dimension_latente(self.X_train, dims=(2, 3, 5, 8, 10))
        def dibujar():
            self.fig_dim.clear()
            ax1 = self.fig_dim.add_subplot(1, 2, 1)
            ax1.plot(ds, tw, "o-", color=PRIMARY, lw=2)
            self._estilo_ejes(ax1, "Trustworthiness vs dimensión", "Dimensión latente", "Trustworthiness")
            ax2 = self.fig_dim.add_subplot(1, 2, 2)
            ax2.plot(ds, mse, "s-", color=ACCENT, lw=2)
            self._estilo_ejes(ax2, "Error de reconstrucción vs dimensión", "Dimensión latente", "MSE")
            self.fig_dim.tight_layout(); self.cv_dim.draw()
        self._ui(dibujar)

    def _step_grid(self):
        if self.X_train is None: raise RuntimeError("Preprocesa primero (pestaña 1).")
        self.res_ae, self.best_ae = rc.grid_search_manual("autoencoder", self.X_train, n_repeticiones=4)
        self.res_um, self.best_um = rc.grid_search_manual("umap", self.X_train, n_repeticiones=3)
        def llenar():
            self.tree_ae.delete(*self.tree_ae.get_children())
            for i, f in enumerate(self.res_ae):
                self.tree_ae.insert("", "end", tags=("best",) if i == 0 else (),
                    values=(f["hidden"], f["activation"], f["alpha"],
                            f"{f['trustworthiness_mean']:.3f}", f"{f['trustworthiness_std']:.3f}",
                            f"{f['continuity_mean']:.3f}", f"{f['mse_mean']:.3f}"))
            self.tree_um.delete(*self.tree_um.get_children())
            for i, f in enumerate(self.res_um):
                self.tree_um.insert("", "end", tags=("best",) if i == 0 else (),
                    values=(f["n_neighbors"], f["min_dist"],
                            f"{f['trustworthiness_mean']:.3f}", f"{f['trustworthiness_std']:.3f}",
                            f"{f['continuity_mean']:.3f}"))
        self._ui(llenar)

    def _entrenar_y_evaluar(self):
        self.ae_final = rc.entrenar_final("autoencoder", self.X_train, self.best_ae)
        self.m_test_ae = rc.evaluar_test("autoencoder", self.ae_final, self.X_test)
        self.emb_train_ae = rc.a_2d(rc.codificar_autoencoder(self.ae_final, self.X_train))

        self.um_final = rc.entrenar_final("umap", self.X_train, self.best_um)
        self.m_test_um = rc.evaluar_test("umap", self.um_final, self.X_test)
        self.emb_train_um = rc.a_2d(self.um_final.transform(self.X_train))

    def _poblar_comparacion(self):
        ba, bu = self.best_ae, self.best_um
        ma, mu = self.m_test_ae, self.m_test_um
        filas = [
            ("Trustworthiness · CV (μ)", ba["trustworthiness_mean"], bu["trustworthiness_mean"], "max"),
            ("Trustworthiness · CV (σ)", ba["trustworthiness_std"], bu["trustworthiness_std"], "min"),
            ("Trustworthiness · Test", ma["trustworthiness"], mu["trustworthiness"], "max"),
            ("Continuity · CV (μ)", ba["continuity_mean"], bu["continuity_mean"], "max"),
            ("Continuity · Test", ma["continuity"], mu["continuity"], "max"),
            ("Error reconstrucción MSE · Test", ma["mse"], mu["mse"], "min"),
            ("Error reconstrucción MAE · Test", ma["mae"], mu["mae"], "min"),
        ]
        self.tree_comp.delete(*self.tree_comp.get_children())
        def _fmt(x):
            if x is None or (isinstance(x, float) and np.isnan(x)): return "n/a"
            return f"{x:.3f}"
        for nombre, va, vu, crit in filas:
            na = isinstance(va, float) and np.isnan(va); nu = isinstance(vu, float) and np.isnan(vu)
            if na and nu: mejor = "—"
            elif nu: mejor = "Autoencoder"
            elif na: mejor = "UMAP"
            elif crit == "max": mejor = "Autoencoder" if va >= vu else "UMAP"
            else: mejor = "Autoencoder" if va <= vu else "UMAP"
            tag = "ae" if mejor == "Autoencoder" else ("um" if mejor == "UMAP" else "")
            self.tree_comp.insert("", "end", values=(nombre, _fmt(va), _fmt(vu), mejor), tags=(tag,))

        def dibujar():
            self.fig_comp.clear()
            paneles = [("Trustworthiness ↑ (test)", ma["trustworthiness"], mu["trustworthiness"]),
                       ("Continuity ↑ (test)", ma["continuity"], mu["continuity"]),
                       ("Error reconstrucción MSE ↓ (test)", ma["mse"], mu["mse"])]
            for i, (tit, vae, vum) in enumerate(paneles, 1):
                ax = self.fig_comp.add_subplot(1, 3, i)
                hae = 0 if (vae is None or np.isnan(vae)) else vae
                hum = 0 if (vum is None or np.isnan(vum)) else vum
                barras = ax.bar(["Autoenc.", "UMAP"], [hae, hum], color=[PRIMARY, ACCENT], width=0.6)
                self._estilo_ejes(ax, tit, "", "")
                for b, v in zip(barras, [vae, vum]):
                    et = "n/a" if (v is None or np.isnan(v)) else f"{v:.3f}"
                    ax.text(b.get_x() + b.get_width()/2, b.get_height(), et, ha="center",
                            va="bottom", fontsize=8, color=TEXT, fontweight="bold")
                ax.margins(y=0.18)
            self.fig_comp.tight_layout(); self.cv_comp.draw()
        self._ui(dibujar)

        ganador = "Autoencoder" if ma["trustworthiness"] >= mu["trustworthiness"] else "UMAP"
        texto = (
            f"VEREDICTO: por trustworthiness en el test, el mejor mapa 2D es {ganador} "
            f"(Autoencoder={ma['trustworthiness']:.3f} vs UMAP={mu['trustworthiness']:.3f}).\n"
            f"Diferencia clave: el AUTOENCODER además RECONSTRUYE los datos "
            f"(MSE test={ma['mse']:.3f}), algo que UMAP no hace; UMAP suele preservar mejor la "
            f"estructura LOCAL en 2D para visualización.\n"
            f"Config. Autoencoder: hidden={ba['hidden']}, activation={ba['activation']}, "
            f"alpha={ba['alpha']}.  Config. UMAP: n_neighbors={bu['n_neighbors']}, min_dist={bu['min_dist']}.\n"
            f"Estabilidad (menor σ en CV): "
            f"{'Autoencoder' if ba['trustworthiness_std'] <= bu['trustworthiness_std'] else 'UMAP'}.")
        self._ui(lambda: (self.txt_ver.delete("1.0", "end"), self.txt_ver.insert("1.0", texto)))

    def _poblar_visual(self):
        def dibujar():
            self.fig_vis.clear()
            for i, (emb, tit, m) in enumerate([
                    (self.emb_train_ae, "Autoencoder", self.m_test_ae),
                    (self.emb_train_um, "UMAP", self.m_test_um)], 1):
                ax = self.fig_vis.add_subplot(1, 2, i)
                if self.ref is not None:
                    ref_tr = np.asarray(self.ref)[self.idx_train]
                    for val, col in zip(np.unique(ref_tr), [PRIMARY, ACCENT, "#EAB308", "#EF4444"]):
                        mask = ref_tr == val
                        ax.scatter(emb[mask, 0], emb[mask, 1], s=16, alpha=0.8,
                                   c=col, label=f"clase {val}", edgecolors="white", linewidths=0.3)
                    ax.legend(fontsize=7, loc="best")
                else:
                    ax.scatter(emb[:, 0], emb[:, 1], s=16, alpha=0.8, c=PRIMARY)
                self._estilo_ejes(ax, f"{tit} (train)  ·  trust(test)={m['trustworthiness']:.3f}",
                                  "Dim 1", "Dim 2")
            self.fig_vis.tight_layout(); self.cv_vis.draw()
        self._ui(dibujar)

        # tabla de perfil por clase de referencia
        perfil = rc.perfil_por_clase(self.X.iloc[self.idx_train], 
                                     np.asarray(self.ref)[self.idx_train] if self.ref is not None else None)
        def llenar_perfil():
            if perfil is None:
                return
            p = perfil.round(2)
            cols = ["clase"] + list(p.columns)
            self.tree_perfil.config(columns=cols)
            for c in cols:
                self.tree_perfil.heading(c, text=c)
                self.tree_perfil.column(c, anchor="center", width=80 if c == "clase" else 105, stretch=False)
            self.tree_perfil.delete(*self.tree_perfil.get_children())
            for cl, fila in p.iterrows():
                self.tree_perfil.insert("", "end", values=[cl] + list(fila))
        self._ui(llenar_perfil)

    def _step_visual(self):
        if self.emb_train_ae is None: raise RuntimeError("Ejecuta el pipeline primero.")
        self._poblar_visual()

    def _step_radar(self):
        """Radar que compara el PERFIL de cada clase de referencia (medias de
        las variables originales, normalizadas 0-1). Ayuda a interpretar qué
        distingue a los grupos que la reducción separa en el mapa."""
        if self.idx_train is None or self.ref is None:
            raise RuntimeError("Ejecuta el pipeline (y debe haber etiqueta de referencia).")
        perfil = rc.perfil_por_clase(self.X.iloc[self.idx_train],
                                     np.asarray(self.ref)[self.idx_train])
        feats, radar = rc.radar_por_clase(perfil)
        # Si hay muchas variables, el radar se satura: usa las 12 más discriminantes.
        if len(feats) > 12:
            sub = perfil[feats]
            disc = (sub.max(axis=0) - sub.min(axis=0)).sort_values(ascending=False)
            sel = disc.index[:12].tolist()
            idxs = [feats.index(f) for f in sel]
            feats = sel
            radar = {cl: [v[i] for i in idxs] for cl, v in radar.items()}
        ang = np.linspace(0, 2 * np.pi, len(feats), endpoint=False).tolist(); ang += ang[:1]
        colores = [PRIMARY, ACCENT, "#EAB308", "#EF4444", "#0891B2"]

        def dibujar():
            self.fig_vis.clear()
            ax = self.fig_vis.add_subplot(1, 1, 1, polar=True)
            for i, (cl, vals) in enumerate(radar.items()):
                v = list(vals) + [vals[0]]; col = colores[i % len(colores)]
                ax.plot(ang, v, color=col, lw=2, label=f"clase {cl}")
                ax.fill(ang, v, color=col, alpha=0.12)
            ax.set_xticks(ang[:-1]); ax.set_xticklabels(feats, fontsize=6, color=TEXT)
            ax.set_yticklabels([])
            ax.set_title("Radar de perfiles por clase de referencia", fontsize=11,
                         fontweight="bold", color=TEXT, pad=18)
            ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=8)
            self.fig_vis.tight_layout(); self.cv_vis.draw()
        self._ui(dibujar)

    # ======================================================================
    # PROYECCIÓN DE NUEVA MUESTRA
    # ======================================================================
    def _construir_inputs(self):
        for w in self.frm_inputs.winfo_children(): w.destroy()
        self.pred_entries = {}
        self.pred_rangos = {}
        self.pred_lbls = {}
        for col in self.num_cols + self.cat_cols:
            celda = ttk.Frame(self.frm_inputs, style="Card.TFrame"); celda.pack(fill="x", pady=2)
            ttk.Label(celda, text=col, style="Card.TLabel", width=20, anchor="w").pack(side="left")
            if col in self.cat_cols:
                vals = sorted(self.df[col].dropna().astype(str).unique().tolist())
                w = ttk.Combobox(celda, values=vals, width=10, state="readonly")
                if vals: w.set(vals[0])
                w.pack(side="left"); self.pred_entries[col] = w
            else:
                serie = pd.to_numeric(self.df[col], errors="coerce").dropna()
                lo, hi = float(serie.min()), float(serie.max())
                if hi <= lo: hi = lo + 1.0
                val = tk.DoubleVar(value=float(serie.median()))
                lbl = ttk.Label(celda, text=f"{val.get():.1f}", style="Card.TLabel", width=7)
                ttk.Scale(celda, from_=lo, to=hi, orient="horizontal", length=120, variable=val,
                          command=lambda v, l=lbl: l.config(text=f"{float(v):.1f}")).pack(side="left")
                lbl.pack(side="left", padx=(6, 0))
                self.pred_entries[col] = val
                self.pred_rangos[col] = (lo, hi)
                self.pred_lbls[col] = lbl

    def _proj_fila_random(self):
        if not self.pred_entries or self.idx_test is None:
            messagebox.showinfo("Proyección", "Ejecuta primero el pipeline."); return
        idx = int(np.random.choice(self.idx_test)); fila = self.df.iloc[idx]
        for col, w in self.pred_entries.items():
            val = fila[col]
            if isinstance(w, ttk.Combobox): w.set(str(val))
            else:
                if not pd.isna(val):
                    lo, hi = self.pred_rangos.get(col, (None, None))
                    v = float(val)
                    if lo is not None: v = min(max(v, lo), hi)
                    w.set(v)
                    if col in self.pred_lbls: self.pred_lbls[col].config(text=f"{v:.1f}")
        self.lbl_status.config(text=f"Cargada fila de prueba #{idx}.")

    def _proyectar(self):
        if not self.pred_entries or self.ae_final is None:
            messagebox.showinfo("Proyección", "Ejecuta primero el pipeline."); return
        data = {}
        for col, w in self.pred_entries.items():
            if col in self.cat_cols:
                val = w.get().strip(); data[col] = [val if val else np.nan]
            else:
                data[col] = [float(w.get())]
        muestra = pd.DataFrame(data)[self.num_cols + self.cat_cols]
        xs = self.preprocesador.transform(muestra)
        p_ae = rc.a_2d(rc.codificar_autoencoder(self.ae_final, xs))[0]
        p_um = rc.a_2d(self.um_final.transform(xs))[0]
        self.chip_ae.config(text=f"Autoencoder  →  ({p_ae[0]:.2f}, {p_ae[1]:.2f})")
        self.chip_um.config(text=f"UMAP  →  ({p_um[0]:.2f}, {p_um[1]:.2f})")

        # Contexto (NO predicción): clase de referencia predominante alrededor.
        ctx = ""
        if self.ref is not None:
            ref_tr = np.asarray(self.ref)[self.idx_train]
            cls_ae, pr_ae = rc.region_referencia_cercana(self.emb_train_ae, ref_tr, p_ae, k=15)
            cls_um, pr_um = rc.region_referencia_cercana(self.emb_train_um, ref_tr, p_um, k=15)
            ctx = (f"\nContexto (NO es predicción del modelo, usa la etiqueta de referencia): "
                   f"en el mapa del Autoencoder la muestra cae en una zona con {pr_ae*100:.0f}% de "
                   f"vecinos de clase «{cls_ae}»; en el de UMAP, {pr_um*100:.0f}% de clase «{cls_um}».")
        self.lbl_proj.config(text="La estrella ★ marca DÓNDE cae la muestra en el mapa 2D aprendido por "
                             "cada modelo. Un reductor de dimensión NO clasifica: solo ubica la muestra "
                             "en el mapa." + ctx)

        def dibujar():
            self.fig_proj.clear()
            for i, (emb, p, tit, col) in enumerate([
                    (self.emb_train_ae, p_ae, "Autoencoder", PRIMARY),
                    (self.emb_train_um, p_um, "UMAP", ACCENT)], 1):
                ax = self.fig_proj.add_subplot(1, 2, i)
                if self.ref is not None:
                    ref_tr = np.asarray(self.ref)[self.idx_train]
                    for val, c in zip(np.unique(ref_tr), ["#94A3B8", "#CBB6F0", "#EAB308", "#EF4444"]):
                        mask = ref_tr == val
                        ax.scatter(emb[mask, 0], emb[mask, 1], s=12, alpha=0.6, c=c)
                else:
                    ax.scatter(emb[:, 0], emb[:, 1], s=12, alpha=0.6, c="#94A3B8")
                ax.scatter([p[0]], [p[1]], s=260, marker="*", c=col, edgecolors="black", linewidths=0.8, zorder=5)
                self._estilo_ejes(ax, tit, "Dim 1", "Dim 2")
            self.fig_proj.tight_layout(); self.cv_proj.draw()
        self._ui(dibujar)

    # ======================================================================
    # EXPORTAR FIGURAS PARA EL INFORME
    # ======================================================================
    def _exportar_figuras(self):
        if self.emb_train_ae is None or self.X_train is None:
            raise RuntimeError("Ejecuta el pipeline primero.")
        import os as _os
        carpeta = _os.path.join(_os.getcwd(), "figuras")
        _os.makedirs(carpeta, exist_ok=True)

        def guardar(fig, nombre):
            fig.savefig(_os.path.join(carpeta, nombre), dpi=130, bbox_inches="tight", facecolor="white")

        # 1) Varianza PCA (scree)
        ks, ratio, acum = rc.varianza_pca(self.X_train, n_componentes=min(15, self.X_train.shape[1]))
        f1 = Figure(figsize=(8, 3.6), facecolor="white"); ax = f1.add_subplot(1, 1, 1)
        ax.bar(ks, [r * 100 for r in ratio], color=PRIMARY, alpha=0.7, label="Individual")
        ax.plot(ks, [a * 100 for a in acum], "o-", color=ACCENT, lw=2, label="Acumulada")
        self._estilo_ejes(ax, "Varianza explicada por PCA", "Componente", "% varianza"); ax.legend(fontsize=8)
        f1.tight_layout(); guardar(f1, "fig1_varianza_pca.png")

        # 2) Dimensión latente
        ds, tw, mse = rc.curva_dimension_latente(self.X_train, dims=(2, 3, 5, 8, 10))
        f2 = Figure(figsize=(9, 3.6), facecolor="white")
        a = f2.add_subplot(1, 2, 1); a.plot(ds, tw, "o-", color=PRIMARY, lw=2)
        self._estilo_ejes(a, "Trustworthiness vs dimensión", "Dim latente", "Trust")
        b = f2.add_subplot(1, 2, 2); b.plot(ds, mse, "s-", color=ACCENT, lw=2)
        self._estilo_ejes(b, "Error reconstrucción vs dimensión", "Dim latente", "MSE")
        f2.tight_layout(); guardar(f2, "fig2_dimension_latente.png")

        # 3) Comparación (barras)
        ma, mu = self.m_test_ae, self.m_test_um
        f3 = Figure(figsize=(9, 3.2), facecolor="white")
        for i, (tit, va, vu) in enumerate([("Trustworthiness ↑", ma["trustworthiness"], mu["trustworthiness"]),
                ("Continuity ↑", ma["continuity"], mu["continuity"]),
                ("MSE ↓ (AE)", ma["mse"], 0)], 1):
            ax = f3.add_subplot(1, 3, i)
            ax.bar(["AE", "UMAP"], [va, vu], color=[PRIMARY, ACCENT], width=0.6)
            self._estilo_ejes(ax, tit, "", "")
        f3.tight_layout(); guardar(f3, "fig3_comparacion.png")

        # 4) Mapas 2D
        f4 = Figure(figsize=(9, 4), facecolor="white")
        for i, (emb, tit, m) in enumerate([(self.emb_train_ae, "Autoencoder", ma),
                                           (self.emb_train_um, "UMAP", mu)], 1):
            ax = f4.add_subplot(1, 2, i)
            if self.ref is not None:
                ref_tr = np.asarray(self.ref)[self.idx_train]
                for val, c in zip(np.unique(ref_tr), [PRIMARY, ACCENT, "#EAB308", "#EF4444"]):
                    mask = ref_tr == val
                    ax.scatter(emb[mask, 0], emb[mask, 1], s=14, alpha=0.8, c=c, label=f"clase {val}")
                ax.legend(fontsize=7)
            else:
                ax.scatter(emb[:, 0], emb[:, 1], s=14, alpha=0.8, c=PRIMARY)
            self._estilo_ejes(ax, f"{tit} · trust(test)={m['trustworthiness']:.3f}", "Dim 1", "Dim 2")
        f4.tight_layout(); guardar(f4, "fig4_mapas_2d.png")

        # 5) Radar por clase
        if self.ref is not None:
            perfil = rc.perfil_por_clase(self.X.iloc[self.idx_train], np.asarray(self.ref)[self.idx_train])
            feats, radar = rc.radar_por_clase(perfil)
            if len(feats) > 12:
                sub = perfil[feats]; disc = (sub.max(axis=0) - sub.min(axis=0)).sort_values(ascending=False)
                sel = disc.index[:12].tolist(); idxs = [feats.index(f) for f in sel]
                feats = sel; radar = {cl: [v[i] for i in idxs] for cl, v in radar.items()}
            ang = np.linspace(0, 2 * np.pi, len(feats), endpoint=False).tolist(); ang += ang[:1]
            colores = [PRIMARY, ACCENT, "#EAB308", "#EF4444"]
            f5 = Figure(figsize=(6.5, 5), facecolor="white"); ax = f5.add_subplot(1, 1, 1, polar=True)
            for i, (cl, vals) in enumerate(radar.items()):
                v = list(vals) + [vals[0]]; ax.plot(ang, v, color=colores[i % len(colores)], lw=2, label=f"clase {cl}")
                ax.fill(ang, v, color=colores[i % len(colores)], alpha=0.12)
            ax.set_xticks(ang[:-1]); ax.set_xticklabels(feats, fontsize=6); ax.set_yticklabels([])
            ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.3, 1.1))
            f5.tight_layout(); guardar(f5, "fig5_radar_clases.png")

        self._ui(lambda: messagebox.showinfo("Figuras exportadas",
                  f"Se guardaron las figuras en:\n{carpeta}"))

    # ======================================================================
    # ORQUESTACIÓN
    # ======================================================================
    def _async(self, funcion, mensaje):
        def worker():
            try:
                self._progress(self.progress["value"], mensaje); funcion()
                self._progress(self.progress["value"], "Listo ✓")
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._ui(lambda: messagebox.showerror("Error", f"{type(e).__name__}: {e}"))
                self._progress(0, "Error (ver consola).")
        threading.Thread(target=worker, daemon=True).start()

    def on_run_all(self):
        if self.df is None:
            self.on_cargar()
            if self.df is None: return
        self.btn_run.config(state="disabled")
        threading.Thread(target=self._pipeline_worker, daemon=True).start()

    def _pipeline_worker(self):
        try:
            self._progress(5, "Preprocesando y dividiendo 80/20…"); self._step_preprocesar()
            self._progress(20, "Curva de dimensión latente…"); self._step_dim()
            self._progress(35, "Grid search Autoencoder + UMAP (puede tardar ~1 min)…"); self._step_grid()
            self._progress(75, "Entrenando modelos finales y evaluando test…"); self._entrenar_y_evaluar()
            self._progress(88, "Comparación de modelos…"); self._poblar_comparacion()
            self._progress(94, "Dibujando proyecciones…"); self._poblar_visual()
            self._progress(98, "Preparando módulo de proyección…")
            self._ui(self._construir_inputs); self._ui(self._proj_fila_random)
            self._progress(100, "Pipeline completo ✓  Revisa todas las pestañas.")
            self._ui(lambda: self.nb.select(4))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._ui(lambda: messagebox.showerror("Error en el pipeline", f"{type(e).__name__}: {e}"))
            self._progress(0, "Error (ver consola).")
        finally:
            self._ui(lambda: self.btn_run.config(state="normal"))


if __name__ == "__main__":
    AppReduccion().mainloop()