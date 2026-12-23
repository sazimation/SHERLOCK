"""Local SHERLOCK encryption and inference workbench."""
import os
from pathlib import Path
import html
import string
import re
import time
import itertools
from collections import Counter
import streamlit as st
from sherlock_linguistic import complete, decode
from sherlock_optimizer import optimize
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(ROOT/'cache'/'huggingface'))
ABC = string.ascii_uppercase
REV = '68377bdc18a2ffec8a0533fef03b1c513a4dd49d'

def split_passage(text, limit):
    """Pack whole sentences up to a soft target; never split a sentence."""
    sentences=[]
    pos=0
    for match in re.finditer(r'[.!?]+[\"\'”’»)]*(?=\s|$)', text):
        end=match.end()
        lo=pos
        while lo<end and text[lo].isspace(): lo+=1
        if lo<end: sentences.append((lo,end))
        pos=end
    lo=pos
    while lo<len(text) and text[lo].isspace(): lo+=1
    end=len(text.rstrip())
    if lo<end: sentences.append((lo,end))
    chunks=[]
    for lo,hi in sentences:
        if chunks and hi-chunks[-1][0]<=limit:
            start=chunks[-1][0]
            chunks[-1]=(start,hi,text[start:hi])
        else: chunks.append((lo,hi,text[lo:hi]))
    return chunks

def infer_mapping(cipher, records):
    """Vote from aligned ciphertext/prediction only; never use reference or key."""
    votes = {c: Counter() for c in ABC}
    for lo, hi, pred in records:
        a, b = cipher[lo:hi].upper(), pred.upper()
        # Match structural positions, not literal encrypted letters.
        mask = lambda t: ''.join('A' if c in ABC else c for c in t)
        for op in Levenshtein.opcodes(mask(a), mask(b)):
            if op.tag != 'equal':
                continue
            for x, y in zip(a[op.src_start:op.src_end], b[op.dest_start:op.dest_end]):
                if x in ABC and y in ABC:
                    votes[x][y] += 1
    return votes

def unique_mapping(forward):
    # Hungarian minimum-cost assignment, with zero-evidence assignments left unknown.
    n=len(ABC); cost=[[-forward[p][c] for c in ABC] for p in ABC]
    u=[0]*(n+1); v=[0]*(n+1); match=[0]*(n+1); way=[0]*(n+1)
    for i in range(1,n+1):
        match[0]=i; j0=0; dist=[float('inf')]*(n+1); used=[False]*(n+1)
        while True:
            used[j0]=True; i0=match[j0]; delta=float('inf'); j1=0
            for j in range(1,n+1):
                if not used[j]:
                    cur=cost[i0-1][j-1]-u[i0]-v[j]
                    if cur<dist[j]: dist[j]=cur; way[j]=j0
                    if dist[j]<delta: delta=dist[j]; j1=j
            for j in range(n+1):
                if used[j]: u[match[j]]+=delta; v[j]-=delta
                else: dist[j]-=delta
            j0=j1
            if match[j0]==0: break
        while j0:
            j1=way[j0]; match[j0]=match[j1]; j0=j1
    result={p:'?' for p in ABC}
    for j in range(1,n+1):
        p,c=ABC[match[j]-1],ABC[j-1]
        if forward[p][c]: result[p]=c
    return result

def statistical_output(cipher, mapping):
    """Apply the same inverse substitution to every ciphertext occurrence."""
    counts = Counter(c for c in mapping.values() if c in ABC)
    inverse = {c:p for p,c in mapping.items() if c in ABC and counts[c]==1}
    return ''.join((inverse.get(c.upper(), '?') if c.isupper() else
                    inverse.get(c.upper(), '?').lower()) if c.upper() in ABC else c
                   for c in cipher)

def aligned_grid(cipher, records, width=80):
    """Align structural positions; show gaps without changing either text."""
    mask=lambda t: ''.join('A' if c.upper() in ABC else c for c in t)
    blocks=[]
    for lo,hi,pred in records:
        a=cipher[lo:hi]; pairs=[]
        for op in Levenshtein.opcodes(mask(a),mask(pred)):
            x=a[op.src_start:op.src_end]; y=pred[op.dest_start:op.dest_end]
            for i in range(max(len(x),len(y))):
                pairs.append((x[i] if i<len(x) else None,y[i] if i<len(y) else None))
        for start in range(0,len(pairs),width):
            block=pairs[start:start+width]
            def cell(c):
                return '<td>'+('·' if c is None else '↵' if c=='\n' else '&nbsp;' if c.isspace() else html.escape(c))+'</td>'
            blocks.append('<table class="pairgrid"><tr><th>Cipher</th>'+''.join(cell(x) for x,y in block)+'</tr><tr><th>Prediction</th>'+''.join(cell(y) for x,y in block)+'</tr></table>')
    return '<div class="pairwrap">'+''.join(blocks)+'</div>'


def evidence_text(counter):
    total=sum(counter.values())
    return ', '.join(f'{c}: {n} ({n/total:.1%})' for c,n in counter.most_common()) if total else 'No evidence'

def hybrid_pipeline(cipher, records):
    votes = infer_mapping(cipher, records)
    forward = {p:Counter({c:votes[c][p] for c in ABC if votes[c][p]}) for p in ABC}
    v4 = unique_mapping(forward)
    total = sum(sum(v.values()) for v in votes.values())
    support = sum(forward[p][c] for p,c in v4.items() if c in ABC)
    agreement = support/total if total else None
    v5, additions = complete(cipher, v4)
    v6, changes = optimize(cipher, v5, agreement, threshold=5.0, penalty=2.0)
    return dict(forward=forward, v4=v4, v5=v5, v6=v6, agreement=agreement,
                statistical=statistical_output(cipher,v4), linguistic=decode(cipher,v5),
                optimized=decode(cipher,v6), additions=additions, changes=changes)

# === FINAL ALPHABET COMPLETION: THREE PANGRAM PROBES ===
# Runs only after V4, V5 and V6, and only for one or two missing assignments.
# Synthetic probes are self-generated, not independent evidence of the true key.
# One missing assignment is forced by bijection (conditional on known mappings).
# Two missing assignments are heuristic; unanimous strict probe preference required.
PANGRAM_PROBES = (
    'THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG.',
    'PACK MY BOX WITH FIVE DOZEN LIQUOR JUGS.',
    'SPHINX OF BLACK QUARTZ, JUDGE MY VOW.',
)

def finish_alphabet(mapping, predict):
    result = dict(mapping)
    missing = [p for p in ABC if result[p] == '?']
    assigned = [result[p] for p in ABC if result[p] != '?']
    free = sorted(set(ABC) - set(assigned))
    if len(missing) not in (1, 2) or len(free) != len(missing) or len(set(assigned)) != len(assigned):
        return result, {}
    if len(missing) == 1:
        result[missing[0]] = free[0]
        return result, {missing[0]: 'Forced by elimination, assuming existing mappings are correct'}
    candidates = [result | dict(zip(missing, order)) for order in itertools.permutations(free)]
    winners = []
    for plain in PANGRAM_PROBES:
        scores = []
        for candidate in candidates:
            synthetic = ''.join(candidate.get(c, c) for c in plain)
            predicted = predict(synthetic).upper()
            scores.append(Levenshtein.distance(plain, predicted))
        if scores[0] == scores[1]:
            return result, {}
        winners.append(min(range(2), key=lambda i: scores[i]))
    if len(set(winners)) != 1:
        return result, {}
    result = candidates[winners[0]]
    return result, {p: 'Tentative synthetic-pangram heuristic; not original ciphertext evidence' for p in missing}
# === END FINAL ALPHABET COMPLETION ===


def highlighted_stage(previous, current, align=False):
    """Highlight output-side edits, not verified plaintext correctness."""
    fragments=[]
    changed=deleted=0
    # V4/V5/V6 preserve positions; raw neural output may insert/delete text.
    if not align and len(previous)==len(current):
        # For fixed substitution stages, compare exact character positions.
        ops=None
    else:
        ops=Levenshtein.opcodes(previous,current)
    if ops is None:
        for i,c in enumerate(current):
            escaped=html.escape(c)
            if previous[i]!=c:
                changed+=1
                fragments.append('<span class="stage-change">'+escaped+'</span>')
            else: fragments.append(escaped)
    else:
        for op in ops:
            part=html.escape(current[op.dest_start:op.dest_end])
            if op.tag=='equal': fragments.append(part)
            else:
                changed+=op.dest_end-op.dest_start
                deleted+=max(0,(op.src_end-op.src_start)-(op.dest_end-op.dest_start))
                if part: fragments.append('<span class="stage-change">'+part+'</span>')
    return '<div class="stage-output">'+''.join(fragments)+'</div>',changed,deleted


def show_stage(previous,current,align=False):
    markup,changed,deleted=highlighted_stage(previous,current,align=align)
    st.markdown(markup,unsafe_allow_html=True)
    st.caption(f'{changed:,} output characters changed or added · {deleted:,} removed' if changed or deleted else 'No changes from previous stage.')

# === PIPELINE ALPHABET CHANGE HIGHLIGHTING ===
def mapping_markup(current, previous=None):
    cells=[]
    for p in ABC:
        c=current[p]
        changed=c in ABC and (previous is None or c!=previous[p])
        cls=' class="stage-change"' if changed else ''
        cells.append(f'<td{cls}>{html.escape(c)}</td>')
    return ('<div class="pipeline-map"><table><tr><th>English</th>'
            + ''.join(f'<th>{p}</th>' for p in ABC)
            + '</tr><tr><th>Cipher</th>' + ''.join(cells) + '</tr></table></div>')

def show_mapping(current, previous=None):
    st.markdown(mapping_markup(current,previous),unsafe_allow_html=True)
    changed=sum(current[p] in ABC and (previous is None or current[p]!=previous[p]) for p in ABC)
    st.caption(f'{changed} mappings established or changed' if changed else 'No mapping changes.')

@st.cache_resource(show_spinner=False, max_entries=1)
def load_model(adapter, device, version):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, ByT5Tokenizer
    local = ROOT/'pilot'/'base'
    base = str(local) if (local/'pytorch_model.bin').exists() else 'google/byt5-small'
    model = AutoModelForSeq2SeqLM.from_pretrained(base, revision=REV, use_kernels=False)
    model = PeftModel.from_pretrained(model, adapter).to(device=device,dtype=torch.float32).eval()
    return model, ByT5Tokenizer()

st.set_page_config(page_title='SHERLOCK | Cipher Lab', layout='wide', initial_sidebar_state='collapsed')
# === PORTAL THEME ===
st.markdown('''<style>
:root {color-scheme:dark;}
.stApp,[data-testid="stAppViewContainer"], [data-testid="stHeader"] {background:#212121;color:#ececec;}
[data-testid="stSidebar"], [data-testid="stSidebarContent"] {background:#171717;color:#ececec;}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,.stApp [data-testid="stMetricValue"] {color:#ececec;}
.stApp [data-testid="stCaptionContainer"] p {color:#a8a8a8;}
.stApp textarea,.stApp input,.stApp [data-baseweb="select"] > div,.stApp [data-baseweb="input"],.stApp [data-baseweb="textarea"] {background:#303030!important;color:#ececec!important;border-color:#454545!important;}
.stApp button[kind="primary"] {background:#ececec;color:#171717;border:1px solid #ececec;border-radius:24px;}
.stApp button[kind="primary"] p {color:#171717;}
.stApp button[kind="secondary"],.stDownloadButton button {background:#303030;color:#ececec;border:1px solid #454545;border-radius:20px;}
.stApp button[kind="secondary"]:hover,.stDownloadButton button:hover {background:#414141;border-color:#777;}
.stApp [data-baseweb="tab"] {color:#b4b4b4;}
.stApp [data-baseweb="tab"][aria-selected="true"] {color:#fff;}
.stApp [data-baseweb="tab-highlight"] {background:#ececec;}
.stApp [data-baseweb="tab-border"] {background:#454545;}
.stApp pre,.stApp [data-testid="stCodeBlock"] {background:#171717!important;color:#ececec!important;border-radius:12px;}
.stApp [data-testid="stExpander"] details {background:#262626;border:1px solid #424242;border-radius:12px;}
.stage-output {background:#171717;color:#ececec;white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.7 monospace;padding:16px;border:1px solid #424242;border-radius:12px;}
.stage-change {color:#86efac!important;background:#22c55e30;font-weight:bold;}
.pipeline-map {overflow-x:auto;margin:8px 0 12px;}
.pipeline-map table {border-collapse:separate;border-spacing:3px;width:auto!important;font:13px monospace;}
.pipeline-map td,.pipeline-map th {min-width:24px;text-align:center;padding:5px!important;border:1px solid #424242;border-radius:4px;background:#262626;color:#ececec;}
.pipeline-map th:first-child {min-width:65px;text-align:left;}
.pipeline-map td.stage-change {background:#16452b!important;border-color:#397b51;}
</style>''',unsafe_allow_html=True)
st.title('SHERLOCK | Cipher Lab')
st.caption('Keyless neural decipherment • Inferred alphabet • Manual correction')
with st.sidebar:
    st.header('Model settings')
    adapter = st.text_input('Adapter directory', str(ROOT/'backups'/'checkpoint-41250'/'best'))
    device = st.selectbox('Inference device', ['cuda','cpu'], help='CUDA is recommended on a supported GPU; CPU is available as a fallback.')
    chunk_size = st.number_input('Target characters per chunk (whole sentences)', min_value=40,max_value=1000,value=150,step=10)
    st.caption('Long sentences remain intact even when they exceed the target. Sentence boundaries are punctuation-based.')
    limit = st.number_input('Minimum output token budget per chunk', min_value=32,max_value=4096,value=192,step=16)
    if st.button('Reload frozen adapter'):
        load_model.clear()
        st.success('Model cache cleared. Next inference reloads the selected adapter.')
    st.caption('Greedy generation, matching the original demo. No key is passed to the model.')

prediction_tab, stats_tab, map_tab = st.tabs(['Decipherment', 'Pipeline & evidence', 'Edit & fix'])
with prediction_tab:
    st.header('Keyless decipherment')
    cipher_input=st.text_area('Paste ciphertext',height=150,key='cipher_input')
    st.caption(f'{len(cipher_input):,} characters · {len(split_passage(cipher_input,int(chunk_size))):,} chunks')
    if any(hi-lo>int(chunk_size) for lo,hi,_ in split_passage(cipher_input,int(chunk_size))):
        st.warning('Some sentences exceed the chunk target and will be processed whole. Very long sentences may require more memory.')
    if st.button('Run decipherment',type='primary'):
        if not cipher_input.strip():
            st.warning('Enter ciphertext first.')
        else:
            try:
                import torch
                import time
                p=Path(adapter).expanduser().resolve()
                if not (p/'adapter_config.json').is_file():
                    raise FileNotFoundError(f'Adapter not found: {p}')
                if device=='cuda' and not torch.cuda.is_available():
                    raise RuntimeError('CUDA is not available.')
                version=tuple((f.name,f.stat().st_mtime_ns) for f in sorted(p.glob('adapter*')))
                with st.spinner('Loading model and deciphering...'):
                    model,tok=load_model(str(p),device,version)
                    start=time.perf_counter()
                    chunks=split_passage(cipher_input,int(chunk_size))
                    progress=st.progress(0.0)
                    status=st.empty()
                    parts=[]; records=[]; previous=0; capped=0
                    with torch.inference_mode():
                        for i,(lo,hi,chunk) in enumerate(chunks,1):
                            inputs=tok(chunk,return_tensors='pt').to(device)
                            cap=max(int(limit),int(inputs['input_ids'].shape[-1])+24)
                            output=model.generate(**inputs,max_new_tokens=cap)
                            pred=tok.decode(output[0],skip_special_tokens=True)
                            capped+=int(len(output[0])-1>=cap)
                            parts.extend([cipher_input[previous:lo],pred]); previous=hi
                            records.append((lo,hi,pred))
                            elapsed=time.perf_counter()-start
                            progress.progress(i/len(chunks))
                            status.caption(f'Chunk {i:,}/{len(chunks):,} | {elapsed:.1f}s elapsed | ETA {elapsed/i*(len(chunks)-i):.1f}s')
                    parts.append(cipher_input[previous:])
                    prediction=''.join(parts)
                    elapsed=time.perf_counter()-start
                with st.spinner('Running statistical and linguistic optimization...'):
                    post_start=time.perf_counter()
                    hybrid=hybrid_pipeline(cipher_input,records)
                    # === BACKGROUND FINAL ALPHABET COMPLETION CALL ===
                    def predict_probe(text):
                        with torch.inference_mode():
                            inputs=tok(text,return_tensors='pt').to(device)
                            cap=max(int(limit),int(inputs['input_ids'].shape[-1])+24)
                            output=model.generate(**inputs,max_new_tokens=cap)
                            return tok.decode(output[0],skip_special_tokens=True)
                    hybrid['final_mapping'], hybrid['completion_notes'] = finish_alphabet(hybrid['v6'], predict_probe)
                    hybrid['final_plaintext'] = decode(cipher_input,hybrid['final_mapping'])
                    # === END BACKGROUND COMPLETION CALL ===
                    hybrid['seconds']=time.perf_counter()-post_start
                st.session_state['hybrid']=hybrid
                st.session_state['v6_result']=(cipher_input,prediction,elapsed,capped,records)
                st.session_state['mapping_run']=st.session_state.get('mapping_run',0)+1
                st.session_state['mapping_reset']=0
            except Exception as e:
                st.exception(e)
if 'v6_result' in st.session_state:
    used,pred,elapsed,capped,records=st.session_state['v6_result']
    hybrid=st.session_state['hybrid']
    with prediction_tab:
        st.subheader('Final prediction')
        st.code(hybrid.get('final_plaintext',hybrid['optimized']),language=None,wrap_lines=True)
        st.download_button('Export plaintext',hybrid.get('final_plaintext',hybrid['optimized']),'sherlock_plaintext.txt')
        st.caption(f"Postprocessing: {hybrid['seconds']:.2f}s")
        with st.expander('Raw neural prediction'):
            st.code(pred,language=None,wrap_lines=True)
        st.caption(f'Generation time: {elapsed:.2f}s (excluding model loading)')
        if capped: st.warning(f'{capped} chunks reached the output token limit; output may be truncated.')
        st.download_button('Export prediction',pred,'prediction.txt')
        if used!=cipher_input: st.warning('Showing the previous inference result. Run decipherment again to refresh.')
    with stats_tab:
        st.header('Pipeline stages')

        st.caption('Green marks characters changed or added relative to the preceding stage, not verified corrections. Removed characters are counted separately. Raw neural output is the baseline.')
        st.subheader('Raw neural prediction')
        st.code(pred,language=None,wrap_lines=True)
        st.subheader('Statistical reconstruction')
        votes = infer_mapping(used, records)
        forward = {p:Counter({c:votes[c][p] for c in ABC if votes[c][p]}) for p in ABC}
        inferred = unique_mapping(forward)
        total = sum(sum(v.values()) for v in votes.values())
        support = sum(forward[p][c] for p,c in inferred.items() if c in ABC)
        result = statistical_output(used, inferred)
        letters = sum(c.upper() in ABC for c in used)
        resolved = sum(c.upper() in ABC and r != '?' for c,r in zip(used,result))
        a,b,c = st.columns(3)
        a.metric('Evidence agreement', f'{support/total:.2%}' if total else 'N/A')
        b.metric('Ciphertext letter coverage', f'{resolved/letters:.2%}' if letters else 'N/A')
        c.metric('Inferred mappings', f'{sum(v in ABC for v in inferred.values())}/26')
        st.caption('Agreement is the fraction of aligned neural letter votes supported by the globally optimal one-to-one mapping. It is not ground-truth accuracy.')
        show_mapping(hybrid['v4'])
        st.caption('Green cells mark established or changed assignments at each stage.')
        st.markdown('**Statistical prediction**')
        show_stage(pred,result,align=True)
        st.download_button('Export statistical prediction',result,'statistical_prediction.txt')
        if resolved < letters: st.warning('Unsupported letters appear as ?. Later stages may resolve them.')
        st.subheader('Linguistic completion')
        show_mapping(hybrid['v5'],hybrid['v4'])
        show_stage(hybrid['statistical'],hybrid['linguistic'])
        st.download_button('Export linguistic prediction',hybrid['linguistic'],'linguistic_prediction.txt')
        st.subheader('Language optimization')
        show_mapping(hybrid['v6'],hybrid['v5'])
        show_stage(hybrid['linguistic'],hybrid['optimized'])
        st.caption('Language optimization runs on inputs of 25–500 characters. Other lengths retain the linguistic result.')
        # Display the completed alphabet, not the intermediate V4 mapping.
        final_mapping = hybrid.get('final_mapping', hybrid['v6'])
        st.subheader('Final inferred alphabet')
        show_mapping(final_mapping,hybrid['v6'])
        if hybrid.get('final_plaintext', hybrid['optimized']) != hybrid['optimized']:
            st.subheader('Final plaintext')
            show_stage(hybrid['optimized'], hybrid['final_plaintext'])
        with st.expander('Mapping evidence and percentages'):
            st.dataframe([{'English':p,'Cipher':final_mapping[p],
                'Evidence':hybrid.get('completion_notes',{}).get(p,evidence_text(forward[p])),
                'Neural vote agreement':f'{forward[p][final_mapping[p]]/sum(forward[p].values()):.1%}' if forward[p] and final_mapping[p] in ABC else 'N/A'} for p in ABC],hide_index=True)
        if used!=cipher_input: st.warning('Showing the previous inference result.')
    with map_tab:
        st.subheader('Edit inferred encryption alphabet (English → cipher)')
        forward=hybrid['forward']
        inferred=hybrid.get('final_mapping',hybrid['v6'])
        if used!=cipher_input: st.warning('Showing the previous inference result.')
        if st.button('Reset edits to model mapping'):
            st.session_state['mapping_reset']=st.session_state.get('mapping_reset',0)+1
        epoch=f"{st.session_state.get('mapping_run',0)}_{st.session_state.get('mapping_reset',0)}"
        st.caption('Edit the bottom row directly. Model row uses the final one-to-one mapping. Red cells indicate duplicate assignments within that row only. ? means unknown. Press Enter or leave a cell to apply an edit.')
        keys={p:f'edit_{epoch}_{p}' for p in ABC}
        for p in ABC:
            if keys[p] not in st.session_state: st.session_state[keys[p]]=inferred[p]
        chosen={p:(st.session_state[keys[p]].strip().upper() or '?') for p in ABC}
        chosen={p:c if c in ABC and len(c)==1 else '?' for p,c in chosen.items()}
        counts=Counter(c for c in chosen.values() if c!='?')
        raw_counts=Counter(c for c in inferred.values() if c!='?')
        st.markdown("""<style>
        .st-key-alphabet_grid [data-testid="stHorizontalBlock"] {gap:2px; flex-wrap:nowrap;}
        .st-key-alphabet_grid [data-testid="stColumn"] {min-width:0;}
        .st-key-alphabet_grid [data-testid="stVerticalBlock"] {gap:4px !important;}
        .st-key-alphabet_grid [data-testid="stMarkdownContainer"] {min-height:36px !important; overflow:visible !important;}
        .st-key-alphabet_grid [data-testid="stMarkdown"] {min-height:36px !important;}
        .st-key-alphabet_grid [data-testid="stTextInput"] {margin:0 !important; min-height:36px !important;}
        .st-key-alphabet_grid [data-testid="stWidgetLabel"] {display:none !important;}
        .st-key-alphabet_grid input {padding:2px !important; text-align:center; font: bold 13px monospace; min-width:0;}
        .st-key-alphabet_grid [data-baseweb="input"] {height:36px !important; min-height:36px !important; border-radius:2px;}
        .mapcell {box-sizing:border-box; height:36px; min-height:36px; display:flex; align-items:center; justify-content:center; border:1px solid #8885; font:bold 13px monospace; border-radius:2px;}
        .maplabel {box-sizing:border-box; height:36px; min-height:36px; display:flex; align-items:center; font-size:12px; font-weight:600;}
        .mapconflict {color:#ff5050; background:#ff505025; border-color:#ff5050;}
        </style>""",unsafe_allow_html=True)
        with st.container(key='alphabet_grid'):
            cols=st.columns([1.8]+[1]*26,gap=None)
            with cols[0]:
                for label in ['English','Model','Your edit']:
                    st.markdown(f'<div class="maplabel">{label}</div>',unsafe_allow_html=True)
            for p,col in zip(ABC,cols[1:]):
                c=inferred[p]
                conflict=c!='?' and raw_counts[c]>1
                duplicate=chosen[p]!='?' and counts[chosen[p]]>1
                evidence=hybrid.get('completion_notes',{}).get(p,evidence_text(forward[p]))
                with col:
                    st.markdown(f'<div class="mapcell">{p}</div>',unsafe_allow_html=True)
                    st.markdown(f'<div class="mapcell {"mapconflict" if conflict else ""}" title="{html.escape(evidence,quote=True)}">{c}</div>',unsafe_allow_html=True)
                    st.text_input(f'Cipher for {p}',key=keys[p],max_chars=1,label_visibility='collapsed')
                    if duplicate:
                        st.html(f'<style>.st-key-{keys[p]} input {{color:#ff5050 !important; background:#ff505025 !important;}} .st-key-{keys[p]} [data-baseweb="input"] {{border:1px solid #ff5050 !important;}}</style>')
        with st.expander('Detailed model mapping evidence'):
            st.caption('Percentages are the share of aligned occurrences of each predicted English letter associated with each cipher letter, not model confidence or accuracy.')
            st.dataframe([{'English':p,'Model':inferred[p],'Evidence':hybrid.get('completion_notes',{}).get(p,evidence_text(forward[p])),'Assigned agreement':f'{forward[p][inferred[p]]/sum(forward[p].values()):.1%}' if inferred[p]!='?' and forward[p] else '—'} for p in ABC],hide_index=True,use_container_width=True)
        duplicates=[c for c,n in counts.items() if n>1]
        if duplicates: st.error('Duplicate ciphertext assignments: '+', '.join(duplicates)+'. Each cipher letter must map to only one English letter.')
        corrected={c:p for p,c in chosen.items() if c!='?' and counts[c]==1}
        unknown=[c for c in ABC if c in used.upper() and c not in corrected]
        if unknown: st.caption('Unresolved ciphertext letters: '+', '.join(unknown)+'. These letters appear as ? until resolved.')
        st.subheader('Ciphertext / raw prediction alignment')
        st.caption('Read each column vertically to identify which cipher letter produced which English letter. Blank cells preserve spaces; · indicates an alignment gap. Rows wrap in blocks of 60 characters.')
        st.markdown("""<style>
        .pairwrap {overflow-x:auto; max-width:100%;}
        .pairgrid {border-collapse:collapse; table-layout:fixed; margin:0 0 12px; width:auto !important; font:13px monospace;}
        .pairgrid td,.pairgrid th {border:1px solid #8885; padding:0 !important; height:28px; min-width:20px; width:20px; text-align:center;}
        .pairgrid th {min-width:90px; width:90px; text-align:left; padding-left:5px !important;}
        </style>""",unsafe_allow_html=True)
        st.markdown(aligned_grid(used,records,60),unsafe_allow_html=True)
        st.subheader('Model + user output')
        st.caption('Starts with the final prediction and reapplies your edited mapping to the entire ciphertext.')
        assisted=statistical_output(used,chosen)
        st.code(assisted,language=None,wrap_lines=True)
        st.download_button('Export assisted plaintext',assisted,'assisted_plaintext.txt')
        st.caption('All unique mappings are applied consistently to the original ciphertext. Unknown or duplicate assignments produce ? until resolved.')
else:
    with stats_tab: st.info('Run decipherment first.')
    with map_tab: st.info('Run decipherment first.')
