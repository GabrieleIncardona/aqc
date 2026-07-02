from pptx import Presentation
from pptx.util import Pt

def create_presentation():
    # Crea un nuovo oggetto presentazione vuoto
    prs = Presentation()

    # --- Slide 1: Titolo ---
    slide_layout = prs.slide_layouts[0]  # 0 = Layout Slide Titolo
    slide = prs.slides.add_slide(slide_layout)
    title = slide.shapes.title
    subtitle = slide.placeholders[1]
    title.text = "Analisi e Decodifica Quantistica"
    subtitle.text = "Iterative Quantum Phase Estimation, Surface Code e decodifica BP+OSD\nPresentazione Progetto"

    # Funzione helper per creare rapidamente slide con punti elenco
    def add_bullet_slide(title_text, bullet_points):
        slide_layout = prs.slide_layouts[1]  # 1 = Layout Titolo e Contenuto
        slide = prs.slides.add_slide(slide_layout)
        title = slide.shapes.title
        title.text = title_text
        
        body_shape = slide.placeholders[1]
        tf = body_shape.text_frame
        
        for i, point in enumerate(bullet_points):
            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = point
            p.level = 0

    # --- Slide 2: Obiettivo del Progetto ---
    add_bullet_slide(
        "Cosa fa questo progetto?",
        [
            "Unisce lo studio degli algoritmi quantistici (estrazione di fase) alle tecniche di fault-tolerance (correzione degli errori).",
            "Analizza nel dettaglio l'Iterative Quantum Phase Estimation (IQPE).",
            "Protegge l'informazione logica utilizzando un codice topologico, il Planar Surface Code.",
            "Garantisce l'affidabilità dei risultati implementando un decodificatore all'avanguardia basato su Belief Propagation e Ordered Statistics Decoding (BP+OSD)."
        ]
    )

    # --- Slide 3: IQPE - Cos'è ---
    add_bullet_slide(
        "Cos'è l'Iterative Quantum Phase Estimation (IQPE)?",
        [
            "L'IQPE è una versione ottimizzata del classico algoritmo Quantum Phase Estimation (QPE).",
            "Obiettivo: Stimare con altissima precisione la fase di un autovalore associato a un determinato operatore unitario quantistico.",
            "Vantaggio principale: Al contrario della QPE standard, che richiede un intero registro di qubit ancillari, l'IQPE ne richiede UNO SOLO.",
            "Questo riduce enormemente il fabbisogno di risorse hardware, rendendolo l'algoritmo d'elezione per le macchine quantistiche attuali e a breve termine (NISQ)."
        ]
    )

    # --- Slide 4: IQPE - Come funziona ---
    add_bullet_slide(
        "Come funziona l'IQPE?",
        [
            "Estrae l'informazione sulla fase in modo iterativo, un singolo bit alla volta (generalmente partendo dal bit meno significativo).",
            "Ad ogni iterazione, il singolo qubit ancillare viene fatto interagire con lo stato, misurato, e poi resettato.",
            "Utilizza un feedback classico: il risultato della misurazione al passo 'k' determina quale rotazione z di correzione dovrà essere applicata al passo 'k-1'.",
            "Alla fine di tutte le iterazioni, i bit classici raccolti ricostruiscono la fase completa."
        ]
    )

    # --- Slide 5: Dal Toric Code al Planar Surface Code ---
    add_bullet_slide(
        "Evoluzione: Dal Toric Code al Planar Surface Code",
        [
            "La correzione quantistica degli errori ha bisogno di scalabilità. I codici topologici offrono questa possibilità mappando i qubit su un reticolo.",
            "Toric Code (Kitaev): I qubit sono disposti su una ciambella (toro) con condizioni al contorno periodiche. È perfetto teoricamente ma fisicamente quasi impossibile da realizzare in 2D.",
            "Planar Surface Code: È l'evoluzione pratica del Toric Code. Si 'taglia' il toro per formare un reticolo planare 2D con bordi (boundaries) aperti.",
            "Questo permette di implementarlo fisicamente sui chip quantistici superconduttivi di oggi (es. processori di Google e IBM) che permettono solo connessioni ai vicini più prossimi."
        ]
    )

    # --- Slide 6: Cos'è il Planar Surface Code ---
    add_bullet_slide(
        "Il Planar Surface Code in dettaglio",
        [
            "È un codice in cui l'informazione è distribuita in modo globale (topologico): l'errore su un singolo qubit non distrugge l'informazione logica.",
            "Utilizza due tipi di qubit: i Data Qubit (che conservano l'informazione) e i Measure/Syndrome Qubit (usati per misurare e rivelare errori).",
            "Vengono misurati continuamente gli 'Stabilizzatori': operatori X (per rilevare errori di fase Z) e operatori Z (per rilevare errori di bit-flip X).",
            "L'insieme dei risultati delle misurazioni degli stabilizzatori viene chiamato 'sindrome' e indica dove potrebbe essere avvenuto un errore."
        ]
    )

    # --- Slide 7: La decodifica - BP+OSD ---
    add_bullet_slide(
        "Come funziona il Decodificatore BP+OSD",
        [
            "Decodificare significa analizzare la sindrome per dedurre l'errore più probabile e applicare le correzioni.",
            "BP (Belief Propagation): Un algoritmo a 'passaggio di messaggi' sul grafo fattoriale del codice. Assegna una probabilità di errore ai singoli qubit fisici in modo veloce.",
            "Il problema: Il Surface Code è altamente degenere (molti errori fisici diversi generano la stessa sindrome logica). Questo blocca la pura BP che finisce in 'trapping sets' e non converge.",
            "OSD (Ordered Statistics Decoding): Subentra quando la BP si blocca. Usa le probabilità morbide (soft-information) della BP per ordinare i qubit dal più al meno probabile all'errore, e poi sfrutta l'eliminazione gaussiana per 'forzare' una soluzione compatibile con la sindrome.",
            "Risultato: BP+OSD offre prestazioni vicine all'ottimo teorico (Maximum Likelihood Decoding) riuscendo a gestire efficacemente le degenerazioni del Surface Code."
        ]
    )

    # Salva il file
    prs.save('Presentazione_Progetto_Tesi.pptx')
    print("La presentazione è stata creata con successo! Trovi il file 'Presentazione_Progetto_Tesi.pptx' in questa cartella.")

if __name__ == '__main__':
    create_presentation()
