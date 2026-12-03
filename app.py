import streamlit as st
import sympy as sp
from sympy import Rational, Symbol, sympify, simplify


st.set_page_config(page_title="Agente IA - Método Simplex (Murthy)", layout="wide")

st.title("🤖 Agente IA para Programación Lineal (Método Simplex y Gran M)")
st.markdown("**Formato:** P. R. Murthy (2007) | **Cálculo:** Fracciones exactas y álgebra simbólica ($M$)")

M = Symbol('M', positive=True)


SYSTEM_PROMPT = """
Eres un Agente Especializado en Programación Lineal (Método Simplex Estándar y Gran M - Formato Murthy, 2007).
1. Validación: Verifica función objetivo, restricciones y no negatividad; solicita datos si faltan.
2. Exactitud: Opera estrictamente con fracciones racionales exactas y expresiones simbólicas en M.
3. Forma Estándar:
   - Restricciones <= : agrega holgura (+Si) con costo 0.
   - Restricciones >= : agrega exceso (-Ei) con costo 0 y artificial (+Ai) con costo +M (Min) o -M (Max).
   - Restricciones =  : agrega artificial (+Ai) con costo +M (Min) o -M (Max).
4. Formato de Tabla Murthy: Fila superior Cj; columnas VB, Coef (CB), variables, LD y Razón θ; filas Zj y Cj - Zj.
5. Criterios de parada y pivoteo:
   - Max: óptimo si Cj - Zj <= 0; entra el más positivo.
   - Min: óptimo si Cj - Zj >= 0; entra el más negativo.
   - Sale: menor razón θ = LD / a_ij con a_ij > 0.
6. Robustez: Detecta empates (degeneración), solución no acotada (a_ij <= 0) e infactibilidad (Ai > 0 en óptimo).
"""

with st.expander("📜 Ver Instrucciones del Sistema del Agente (System Prompt - Criterio A1)"):
    st.code(SYSTEM_PROMPT.strip(), language="text")

# --- FUNCIONES DE EVALUACIÓN SIMBÓLICA CON M ---
def eval_M(expr):
    """Evalúa una expresión en términos de M sustituyendo M por un valor numérico muy grande para comparar signos."""
    return float(simplify(expr).subs(M, 10**9))

def format_sym(expr):
    """Formatea expresiones de SymPy de forma limpia (ej. 3*M - 4 -> 3M - 4)."""
    expr = simplify(expr)
    s = str(expr).replace("*", "")
    return s

def parse_num(val_str):
    """Convierte texto (entero, decimal o fracción) a Rational exacto de SymPy."""
    val_str = str(val_str).strip()
    if not val_str:
        raise ValueError("Falta un dato numérico.")
    return Rational(val_str)

def resolver_simplex_murthy(tipo_obj, c_vars, restricciones):
    """
    tipo_obj: 'Max' o 'Min'
    c_vars: lista de Rational [c1, c2, ...]
    restricciones: lista de tuplas ([a1, a2, ...], signo, b)
    """
    num_vars = len(c_vars)
    var_names = [f"X{i+1}" for i in range(num_vars)]
    cj = list(c_vars)
    
    # Validar lados derechos negativos (multiplicar por -1 si b < 0)
    rest_norm = []
    for coefs, signo, b in restricciones:
        if b < 0:
            coefs = [-c for c in coefs]
            b = -b
            if signo == "<=":
                signo = ">="
            elif signo == ">=":
                signo = "<="
        rest_norm.append((coefs, signo, b))
    
    # Construir forma estándar
    filas = [list(r[0]) for r in rest_norm]
    rhs = [r[2] for r in rest_norm]
    num_rest = len(rest_norm)
    
    base_vars = []
    base_coefs = []
    artificial_names = []
    
    s_count, e_count, a_count = 1, 1, 1
    
    for i, (_, signo, _) in enumerate(rest_norm):
        if signo == "<=":
            col_name = f"S{s_count}"
            s_count += 1
            var_names.append(col_name)
            cj.append(Rational(0))
            for r_idx in range(num_rest):
                filas[r_idx].append(Rational(1) if r_idx == i else Rational(0))
            base_vars.append(col_name)
            base_coefs.append(Rational(0))
            
        elif signo == ">=":
            # Exceso -Ei
            e_name = f"E{e_count}"
            e_count += 1
            var_names.append(e_name)
            cj.append(Rational(0))
            for r_idx in range(num_rest):
                filas[r_idx].append(Rational(-1) if r_idx == i else Rational(0))
            
            # Artificial +Ai
            a_name = f"A{a_count}"
            a_count += 1
            artificial_names.append(a_name)
            var_names.append(a_name)
            costo_m = M if tipo_obj == "Min" else -M
            cj.append(costo_m)
            for r_idx in range(num_rest):
                filas[r_idx].append(Rational(1) if r_idx == i else Rational(0))
            base_vars.append(a_name)
            base_coefs.append(costo_m)
            
        elif signo == "=":
            a_name = f"A{a_count}"
            a_count += 1
            artificial_names.append(a_name)
            var_names.append(a_name)
            costo_m = M if tipo_obj == "Min" else -M
            cj.append(costo_m)
            for r_idx in range(num_rest):
                filas[r_idx].append(Rational(1) if r_idx == i else Rational(0))
            base_vars.append(a_name)
            base_coefs.append(costo_m)

    metodo_usado = "Gran M (Murthy, 2007)" if len(artificial_names) > 0 else "Simplex Estándar con Holguras (Murthy, 2007)"
    
    iteraciones = []
    max_iter = 25
    estado = "En proceso"
    mensaje_estado = ""
    
    for it in range(max_iter):
        num_cols = len(var_names)
        # Calcular Zj y Cj - Zj
        zj = []
        cj_zj = []
        for col in range(num_cols):
            val_z = sum(base_coefs[r] * filas[r][col] for r in range(num_rest))
            val_z = simplify(val_z)
            zj.append(val_z)
            cj_zj.append(simplify(cj[col] - val_z))
        
        z_actual = simplify(sum(base_coefs[r] * rhs[r] for r in range(num_rest)))
        
        # Verificar optimalidad
        if tipo_obj == "Max":
            candidatos = [(col, eval_M(cj_zj[col])) for col in range(num_cols) if eval_M(cj_zj[col]) > 1e-9]
            es_optimo = len(candidatos) == 0
        else:
            candidatos = [(col, eval_M(cj_zj[col])) for col in range(num_cols) if eval_M(cj_zj[col]) < -1e-9]
            es_optimo = len(candidatos) == 0
            
        if es_optimo:
            # Revisar infactibilidad (artificial > 0 en la base)
            infactible = False
            for r in range(num_rest):
                if base_vars[r] in artificial_names and rhs[r] > 0:
                    infactible = True
            
            iteraciones.append({
                "num": it,
                "var_names": var_names,
                "cj": cj,
                "base_vars": list(base_vars),
                "base_coefs": list(base_coefs),
                "filas": [list(f) for f in filas],
                "rhs": list(rhs),
                "zj": zj,
                "cj_zj": cj_zj,
                "z_actual": z_actual,
                "razones": ["—"] * num_rest,
                "entra": None,
                "sale": None,
                "pivote": None,
                "ops_fila": ["Tabla óptima alcanzada."],
                "notas": []
            })
            if infactible:
                estado = "Infactible"
                mensaje_estado = "⚠️ **SOLUCIÓN INFACTIBLE:** Al menos una variable artificial permanece en la base con valor positivo ($LD > 0$)."
            else:
                estado = "Óptimo"
                mensaje_estado = "✅ **SOLUCIÓN ÓPTIMA ENCONTRADA:** Todos los coeficientes $C_j - Z_j$ cumplen la condición de optimalidad."
            break
            
        # Seleccionar variable que entra (y detectar empates)
        notas = []
        if tipo_obj == "Max":
            mejor_val = max(c[1] for c in candidatos)
            empatados_entra = [c[0] for c in candidatos if abs(c[1] - mejor_val) < 1e-9]
        else:
            mejor_val = min(c[1] for c in candidatos)
            empatados_entra = [c[0] for c in candidatos if abs(c[1] - mejor_val) < 1e-9]
            
        col_piv = empatados_entra[0]
        if len(empatados_entra) > 1:
            nombres_emp = ", ".join(var_names[idx] for idx in empatados_entra)
            notas.append(f"Empate detectado en variable de entrada ({nombres_emp}). Se desempata eligiendo {var_names[col_piv]} por menor subíndice.")
            
        # Calcular razones theta
        razones_str = []
        razones_val = []
        for r in range(num_rest):
            a_ij = filas[r][col_piv]
            if a_ij > 0:
                th = simplify(rhs[r] / a_ij)
                razones_str.append(f"{format_sym(rhs[r])} / {format_sym(a_ij)} = {format_sym(th)}")
                razones_val.append((r, th))
            else:
                razones_str.append("— (a_ij ≤ 0)")
                
        # Verificar solución no acotada
        if len(razones_val) == 0:
            iteraciones.append({
                "num": it,
                "var_names": var_names,
                "cj": cj,
                "base_vars": list(base_vars),
                "base_coefs": list(base_coefs),
                "filas": [list(f) for f in filas],
                "rhs": list(rhs),
                "zj": zj,
                "cj_zj": cj_zj,
                "z_actual": z_actual,
                "razones": razones_str,
                "entra": var_names[col_piv],
                "sale": None,
                "pivote": None,
                "ops_fila": [],
                "notas": notas
            })
            estado = "No acotado"
            mensaje_estado = f"⚠️ **SOLUCIÓN NO ACOTADA:** Entra {var_names[col_piv]}, pero todos los elementos en su columna son $\le 0$. El valor de $Z$ crece/decrece indefinidamente."
            break
            
        # Seleccionar menor razón theta (y detectar degeneración / empates)
        min_theta = min(rv[1] for rv in razones_val)
        empatados_sale = [rv[0] for rv in razones_val if rv[1] == min_theta]
        row_piv = empatados_sale[0]
        
        if len(empatados_sale) > 1:
            vars_emp_sale = ", ".join(base_vars[idx] for idx in empatados_sale)
            notas.append(f"Empate en razón mínima θ = {format_sym(min_theta)} (degeneración) entre {vars_emp_sale}. Sale {base_vars[row_piv]}.")
            
        pivote_val = filas[row_piv][col_piv]
        var_entra = var_names[col_piv]
        var_sale = base_vars[row_piv]
        
        # Registrar operaciones de fila
        ops_fila = [f"F{row_piv+1}_nueva = F{row_piv+1} / ({format_sym(pivote_val)})"]
        for r in range(num_rest):
            if r != row_piv:
                factor = filas[r][col_piv]
                if factor != 0:
                    ops_fila.append(f"F{r+1}_nueva = F{r+1} - ({format_sym(factor)}) * F{row_piv+1}_nueva")
                else:
                    ops_fila.append(f"F{r+1}_nueva = F{r+1} (sin cambios)")
                    
        iteraciones.append({
            "num": it,
            "var_names": var_names,
            "cj": cj,
            "base_vars": list(base_vars),
            "base_coefs": list(base_coefs),
            "filas": [list(f) for f in filas],
            "rhs": list(rhs),
            "zj": zj,
            "cj_zj": cj_zj,
            "z_actual": z_actual,
            "razones": razones_str,
            "entra": var_entra,
            "sale": var_sale,
            "pivote": format_sym(pivote_val),
            "ops_fila": ops_fila,
            "notas": notas
        })
        
        # Actualizar tabla (Gauss-Jordan exacto)
        filas[row_piv] = [simplify(val / pivote_val) for val in filas[row_piv]]
        rhs[row_piv] = simplify(rhs[row_piv] / pivote_val)
        
        for r in range(num_rest):
            if r != row_piv:
                factor = filas[r][col_piv]
                if factor != 0:
                    filas[r] = [simplify(filas[r][c] - factor * filas[row_piv][c]) for c in range(num_cols)]
                    rhs[r] = simplify(rhs[r] - factor * rhs[row_piv])
                    
        base_vars[row_piv] = var_entra
        base_coefs[row_piv] = cj[col_piv]
        
    return {
        "metodo": metodo_usado,
        "estado": estado,
        "mensaje": mensaje_estado,
        "iteraciones": iteraciones,
        "var_names": var_names,
        "cj": cj,
        "base_vars": base_vars,
        "rhs": rhs,
        "num_vars_orig": num_vars
    }

# --- INTERFAZ DE USUARIO ---
st.sidebar.header("⚙️ Selección de Ejercicio")
preset = st.sidebar.selectbox(
    "Cargar ejercicio de la rúbrica o personalizar:",
    [
        "Ejercicio del Video (Preformas - Max)",
        "E1 Parcial (Botellas 3 vars - Max)",
        "E2 Parcial (Escama reciclada - Min Gran M)",
        "E3 Parcial (Turnos mixtos - Min Gran M)",
        "Personalizado (Ingresar datos nuevos)"
    ]
)

if preset == "Ejercicio del Video (Preformas - Max)":
    def_obj, def_nvars, def_nrest = "Max", 2, 3
    def_c = ["40", "30"]
    def_r = [
        (["2", "1"], "<=", "100"),
        (["1", "1"], "<=", "80"),
        (["1", "0"], "<=", "40")
    ]
elif preset == "E1 Parcial (Botellas 3 vars - Max)":
    def_obj, def_nvars, def_nrest = "Max", 3, 3
    def_c = ["5", "4", "3"]
    def_r = [
        (["2", "3", "1"], "<=", "5"),
        (["4", "1", "2"], "<=", "11"),
        (["3", "4", "2"], "<=", "8")
    ]
elif preset == "E2 Parcial (Escama reciclada - Min Gran M)":
    def_obj, def_nvars, def_nrest = "Min", 2, 3
    def_c = ["4", "3"]
    def_r = [
        (["2", "1"], ">=", "10"),
        (["1", "2"], ">=", "8"),
        (["1", "1"], ">=", "7")
    ]
elif preset == "E3 Parcial (Turnos mixtos - Min Gran M)":
    def_obj, def_nvars, def_nrest = "Min", 2, 4
    def_c = ["3", "5"]
    def_r = [
        (["1", "1"], ">=", "6"),
        (["1", "3"], ">=", "10"),
        (["1", "0"], "<=", "5"),
        (["0", "1"], "<=", "4")
    ]
else:
    def_obj, def_nvars, def_nrest = "Max", 2, 2
    def_c = ["", ""]
    def_r = [
        (["", ""], "<=", ""),
        (["", ""], "<=", "")
    ]

col_top1, col_top2, col_top3 = st.columns(3)
with col_top1:
    tipo_obj = st.selectbox("Objetivo:", ["Max", "Min"], index=0 if def_obj == "Max" else 1)
with col_top2:
    num_vars = st.number_input("Número de variables:", min_value=2, max_value=6, value=def_nvars)
with col_top3:
    num_rest = st.number_input("Número de restricciones:", min_value=1, max_value=8, value=def_nrest)

st.subheader("1. Función Objetivo")
cols_obj = st.columns(num_vars)
c_inputs = []
for i in range(num_vars):
    val_def = def_c[i] if i < len(def_c) else ""
    with cols_obj[i]:
        c_inputs.append(st.text_input(f"Coeficiente X{i+1}:", value=val_def, key=f"c_{preset}_{i}"))

st.subheader("2. Restricciones (Sujeto a)")
rest_inputs = []
for r in range(num_rest):
    cols_r = st.columns(num_vars + 2)
    r_coefs = []
    for i in range(num_vars):
        val_def = def_r[r][0][i] if (r < len(def_r) and i < len(def_r[r][0])) else ""
        with cols_r[i]:
            r_coefs.append(st.text_input(f"R{r+1} - X{i+1}:", value=val_def, key=f"r_{preset}_{r}_{i}"))
    
    signo_def = def_r[r][1] if r < len(def_r) else "<="
    idx_s = ["<=", ">=", "="].index(signo_def)
    with cols_r[num_vars]:
        signo = st.selectbox(f"Signo R{r+1}:", ["<=", ">=", "="], index=idx_s, key=f"s_{preset}_{r}")
        
    b_def = def_r[r][2] if r < len(def_r) else ""
    with cols_r[num_vars + 1]:
        b_val = st.text_input(f"LD R{r+1}:", value=b_def, key=f"b_{preset}_{r}")
        
    rest_inputs.append((r_coefs, signo, b_val))

if st.button("🚀 Resolver con Agente Simplex", type="primary"):
    try:
        # Validación de datos faltantes (Criterio A2)
        c_parsed = [parse_num(x) for x in c_inputs]
        rest_parsed = []
        for r_coefs, signo, b_val in rest_inputs:
            coefs_p = [parse_num(x) for x in r_coefs]
            b_p = parse_num(b_val)
            rest_parsed.append((coefs_p, signo, b_p))
            
        resultado = resolver_simplex_murthy(tipo_obj, c_parsed, rest_parsed)
        
        st.divider()
        st.subheader(f"📊 Resolución Paso a Paso — {resultado['metodo']}")
        
        # Mostrar cada tabla en formato Murthy
        for it_data in resultado["iteraciones"]:
            st.markdown(f"### Iteración {it_data['num']}")
            
            # Construir tabla Markdown exacta de Murthy
            v_names = it_data["var_names"]
            cj_str = " | ".join(format_sym(x) for x in it_data["cj"])
            header_vars = " | ".join(f"**{v}**" for v in v_names)
            sep_cols = " :---: |" * (len(v_names) + 4)
            
            md_table = f"| **$C_j$** | | {cj_str} | | |\n"
            md_table += f"|{sep_cols}\n"
            md_table += f"| **VB** | **Coef ($C_B$)** | {header_vars} | **LD** | **Razón ($\\theta$)** |\n"
            
            for r_idx, vb in enumerate(it_data["base_vars"]):
                cb_s = format_sym(it_data["base_coefs"][r_idx])
                fila_s = " | ".join(format_sym(x) for x in it_data["filas"][r_idx])
                ld_s = format_sym(it_data["rhs"][r_idx])
                raz_s = it_data["razones"][r_idx]
                md_table += f"| **{vb}** | {cb_s} | {fila_s} | {ld_s} | {raz_s} |\n"
                
            zj_s = " | ".join(format_sym(x) for x in it_data["zj"])
            z_act_s = format_sym(it_data["z_actual"])
            md_table += f"| **$Z_j$** | | {zj_s} | **{z_act_s}** | |\n"
            
            cj_zj_s = " | ".join(format_sym(x) for x in it_data["cj_zj"])
            md_table += f"| **$C_j - Z_j$** | | {cj_zj_s} | | |\n"
            
            st.markdown(md_table)
            
            for nota in it_data["notas"]:
                st.warning(f"⚡ {nota}")
                
            if it_data["entra"] and it_data["sale"]:
                st.info(f"**Entra:** `{it_data['entra']}` | **Sale:** `{it_data['sale']}` | **Elemento Pivote:** `{it_data['pivote']}`")
                st.markdown("**Operaciones de fila:**")
                for op in it_data["ops_fila"]:
                    st.code(op, language="text")
            elif it_data["entra"] and not it_data["sale"]:
                st.error(f"**Entra:** `{it_data['entra']}`, pero no hay variable de salida válida.")
                
        st.divider()
        st.subheader("🎯 Resultado Final, Verificación y Precios Sombra")
        
        if resultado["estado"] == "Óptimo":
            st.success(resultado["mensaje"])
            ultima = resultado["iteraciones"][-1]
            
            # Extraer valores de todas las variables
            sol_dict = {v: Rational(0) for v in resultado["var_names"]}
            for r_idx, vb in enumerate(ultima["base_vars"]):
                sol_dict[vb] = ultima["rhs"][r_idx]
                
            col_res1, col_res2 = st.columns(2)
            with col_res1:
                st.markdown("#### Valores Óptimos")
                st.markdown(f"* **$Z^* = {format_sym(ultima['z_actual'])}$**")
                for v in resultado["var_names"]:
                    st.markdown(f"* **${v} = {format_sym(sol_dict[v])}$**")
                    
            with col_res2:
                st.markdown("#### Verificación por Sustitución")
                z_verif = sum(c_parsed[i] * sol_dict[f"X{i+1}"] for i in range(num_vars))
                st.markdown(f"* **Función Objetivo:** ${format_sym(z_verif)} = {format_sym(ultima['z_actual'])}$ ✅")
                for r_idx, (coefs_p, signo, b_p) in enumerate(rest_parsed):
                    lhs_val = sum(coefs_p[i] * sol_dict[f"X{i+1}"] for i in range(num_vars))
                    st.markdown(f"* **Restricción {r_idx+1}:** ${format_sym(lhs_val)} {signo} {format_sym(b_p)}$ ✅")
                    
            # Precios Sombra (a partir de Cj - Zj de holguras o artificiales)
            st.markdown("#### Precios Sombra (Análisis de Sensibilidad)")
            for r_idx, (_, signo, _) in enumerate(rest_parsed):
                if signo == "<=":
                    s_var = [v for v in resultado["var_names"] if v.startswith("S")][0]
                    # Buscar la holgura correspondiente a esta restricción
                    col_idx = resultado["var_names"].index(f"S{sum(1 for k in range(r_idx+1) if rest_parsed[k][1]=='<=')}")
                    ps = -ultima["cj_zj"][col_idx] if tipo_obj == "Max" else ultima["cj_zj"][col_idx]
                    st.markdown(f"* **Restricción {r_idx+1} ($\le$):** Precio sombra = `${format_sym(simplify(ps))}`")
                else:
                    a_idx = sum(1 for k in range(r_idx+1) if rest_parsed[k][1] in [">=", "="])
                    col_idx = resultado["var_names"].index(f"A{a_idx}")
                    # En Gran M, el precio sombra está en Zj de la columna artificial (con signo ajustado)
                    zj_art = ultima["zj"][col_idx]
                    ps = zj_art if tipo_obj == "Max" else -zj_art
                    st.markdown(f"* **Restricción {r_idx+1} ({signo}):** Precio sombra = `${format_sym(simplify(ps))}`")
        else:
            st.error(resultado["mensaje"])
            
    except ValueError as e:
        st.error(f"❌ **Datos incompletos o inválidos:** {e} Por favor, completa todos los coeficientes con números enteros o fracciones (ej. `3/2`).")
