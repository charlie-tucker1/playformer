"""Generate the PlayFormer technical deep-dive PDF."""

from fpdf import FPDF

class WriteupPDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(120, 120, 120)
            self.cell(0, 10, "PlayFormer: An NFL Play-Prediction Transformer -- Technical Deep Dive", align="C")
            self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def chapter_title(self, title):
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(20, 60, 120)
        self.ln(4)
        self.cell(0, 10, title)
        self.ln(8)
        # underline
        self.set_draw_color(20, 60, 120)
        self.set_line_width(0.5)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(6)

    def section_title(self, title):
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(40, 80, 140)
        self.ln(3)
        self.cell(0, 8, title)
        self.ln(7)

    def subsection_title(self, title):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(60, 60, 60)
        self.ln(2)
        self.cell(0, 7, title)
        self.ln(6)

    def body_text(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5.5, text)
        self.ln(2)

    def emphasis_text(self, text):
        self.set_font("Helvetica", "I", 10)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5.5, text)
        self.ln(2)

    def code_block(self, text):
        self.set_font("Courier", "", 8.5)
        self.set_text_color(30, 30, 30)
        self.set_fill_color(240, 240, 245)
        x = self.get_x()
        y = self.get_y()
        lines = text.split("\n")
        block_h = len(lines) * 4.5 + 4
        if y + block_h > self.h - self.b_margin:
            self.add_page()
            y = self.get_y()
        self.rect(x, y, self.w - self.l_margin - self.r_margin, block_h, "F")
        self.ln(2)
        for line in lines:
            self.cell(0, 4.5, "  " + line)
            self.ln(4.5)
        self.ln(3)

    def bullet(self, text, indent=10):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(30, 30, 30)
        x = self.get_x()
        self.set_x(x + indent)
        self.cell(4, 5.5, "-")
        self.multi_cell(self.w - self.l_margin - self.r_margin - indent - 4, 5.5, text)
        self.ln(1)

    def key_value(self, key, value):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(30, 30, 30)
        self.cell(55, 5.5, key + ":")
        self.set_font("Helvetica", "", 10)
        self.cell(0, 5.5, str(value))
        self.ln(5.5)

    def callout_box(self, title, text):
        self.set_fill_color(230, 242, 255)
        self.set_draw_color(60, 120, 200)
        self.set_line_width(0.3)
        x = self.get_x()
        y = self.get_y()
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(20, 60, 120)
        # estimate height
        lines = len(text) / 85 + 2
        h = max(lines * 5.5 + 12, 20)
        if y + h > self.h - self.b_margin:
            self.add_page()
            y = self.get_y()
        w = self.w - self.l_margin - self.r_margin
        self.rect(x, y, w, h, "DF")
        self.set_xy(x + 3, y + 2)
        self.cell(0, 6, title)
        self.set_xy(x + 3, y + 9)
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(30, 30, 30)
        self.multi_cell(w - 6, 5, text)
        self.set_y(y + h + 3)

    def diagram_box(self, title, content_lines):
        self.set_fill_color(250, 250, 250)
        self.set_draw_color(150, 150, 150)
        self.set_line_width(0.3)
        x = self.get_x()
        y = self.get_y()
        w = self.w - self.l_margin - self.r_margin
        h = len(content_lines) * 5 + 16
        if y + h > self.h - self.b_margin:
            self.add_page()
            y = self.get_y()
        self.rect(x, y, w, h, "DF")
        self.set_xy(x + 3, y + 2)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(80, 80, 80)
        self.cell(0, 5, title)
        self.set_xy(x + 5, y + 10)
        self.set_font("Courier", "", 8)
        self.set_text_color(40, 40, 40)
        for line in content_lines:
            self.cell(0, 5, line)
            self.ln(5)
        self.set_y(y + h + 4)


def build_pdf():
    pdf = WriteupPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # =========================================================================
    # TITLE PAGE
    # =========================================================================
    pdf.ln(40)
    pdf.set_font("Helvetica", "B", 28)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 15, "PlayFormer", align="C")
    pdf.ln(14)
    pdf.set_font("Helvetica", "", 14)
    pdf.set_text_color(60, 60, 60)
    pdf.cell(0, 10, "A Sequence-Modeling Transformer for NFL Play-Type Prediction", align="C")
    pdf.ln(12)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, "Technical Deep Dive", align="C")
    pdf.ln(30)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 6, "Best result: Macro F1 = 0.863  |  146 experiments  |  2006-2024 NFL data", align="C")
    pdf.ln(8)
    pdf.cell(0, 6, "Architecture: Dual-head causal Transformer with EMA + R-Drop", align="C")

    # =========================================================================
    # TABLE OF CONTENTS
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("Table of Contents")
    toc = [
        ("1.", "The Big Picture: What PlayFormer Does"),
        ("2.", "The Data: nflfastR Play-by-Play"),
        ("3.", "Feature Engineering: What the Model Sees"),
        ("4.", "Drive Sequences: Why Order Matters"),
        ("5.", "The Transformer Architecture"),
        ("6.", "The Dual-Head Design"),
        ("7.", "Combining the Heads: Joint Probability"),
        ("8.", "The Training Recipe"),
        ("9.", "What Makes It Good: Key Techniques"),
        ("10.", "The Full Forward Pass (Step by Step)"),
        ("11.", "Results and What They Mean"),
        ("12.", "Intuition: Why This Works"),
    ]
    pdf.set_font("Helvetica", "", 11)
    for num, title in toc:
        pdf.set_text_color(30, 30, 30)
        pdf.cell(12, 7, num)
        pdf.set_text_color(20, 60, 120)
        pdf.cell(0, 7, title)
        pdf.ln(7)

    # =========================================================================
    # CHAPTER 1: THE BIG PICTURE
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("1. The Big Picture: What PlayFormer Does")

    pdf.body_text(
        "PlayFormer predicts what type of play an NFL offense will call next. Given the "
        "current game situation (down, distance, field position, score, time remaining, etc.) "
        "and the history of plays in the current drive, it classifies the upcoming play into "
        "one of four categories:"
    )

    pdf.bullet("Pass (55% of plays) -- quarterback throws the ball")
    pdf.bullet("Run (35% of plays) -- a rushing play (handoff, QB keeper, etc.)")
    pdf.bullet("Punt (7% of plays) -- kicking the ball away on 4th down")
    pdf.bullet("Field Goal (3% of plays) -- attempting a kick through the uprights")
    pdf.ln(2)

    pdf.body_text(
        "This is fundamentally a classification problem, but with a twist: plays within a "
        "drive are not independent. A team that just completed two long passes is in a "
        "different decision space than one that just failed on two consecutive runs. "
        "PlayFormer captures this sequential dependency using a Transformer architecture "
        "that attends over the full drive history."
    )

    pdf.callout_box(
        "The Core Insight",
        "Most prior work treats each play as an independent prediction -- feed in the current game state, "
        "get a prediction. PlayFormer instead treats each drive as a SEQUENCE: the model sees all previous "
        "plays in the drive and uses attention to decide which historical context matters for the current "
        "prediction. This is analogous to how GPT processes sentences -- each word (play) attends to all "
        "previous words (plays) to make its prediction."
    )

    pdf.section_title("Why four classes instead of two?")
    pdf.body_text(
        "Most published work on play prediction only attempts binary pass/run classification, "
        "ignoring punts and field goals entirely (or filtering them out). PlayFormer tackles "
        "the harder 4-class problem because:"
    )
    pdf.bullet(
        "Punts and field goals are strategically important -- predicting when a team will "
        "kick instead of going for it on 4th down is valuable for defensive game-planning."
    )
    pdf.bullet(
        "The 4-class problem is more realistic -- a real defense needs to prepare for all "
        "four possibilities, not just pass and run."
    )
    pdf.bullet(
        "Macro F1 on 4 classes is a harder metric that requires the model to handle rare "
        "classes (3% field goals) well, not just majority classes."
    )

    # =========================================================================
    # CHAPTER 2: THE DATA
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("2. The Data: nflfastR Play-by-Play")

    pdf.body_text(
        "PlayFormer is trained on publicly available NFL play-by-play data from nflfastR, "
        "a comprehensive R package (with Python-accessible Parquet files) maintained by the "
        "nflverse community. Each row in the dataset represents a single play and contains "
        "~350 columns covering everything from pre-snap game state to post-play outcomes."
    )

    pdf.section_title("Data splits (temporal)")
    pdf.body_text(
        "The data is split by season to prevent any information leakage across time. This "
        "is critical -- a random split could put plays from the same game in both train and "
        "test, leaking game-specific patterns."
    )
    pdf.key_value("Training", "2006-2022 seasons (~400K+ plays, ~80K drives)")
    pdf.key_value("Validation", "2023 season (~20K plays, used for early stopping)")
    pdf.key_value("Test", "2024 season (~20K plays, held out, never touched)")
    pdf.ln(2)

    pdf.section_title("Play filtering")
    pdf.body_text(
        "Not every play in the nflfastR dataset is relevant. We filter down to real "
        "offensive play-calling decisions:"
    )
    pdf.bullet("Keep only regular season and postseason (remove preseason)")
    pdf.bullet("Remove two-point conversions and extra points (not play-calling decisions)")
    pdf.bullet("Remove QB kneels and spikes (game-clock management, not strategic choices)")
    pdf.bullet("Keep only plays labeled as pass, run, punt, or field_goal")
    pdf.ln(2)

    pdf.section_title("The leakage problem")
    pdf.body_text(
        "The most critical constraint in this project is avoiding data leakage. The nflfastR "
        "dataset contains both pre-snap information (what was known before the play) and "
        "post-snap outcomes (what happened during/after the play). Using post-snap features "
        "to predict play type would be cheating -- like predicting whether a pass was called "
        "by looking at whether a completion occurred."
    )

    pdf.callout_box(
        "The Leakage Rule",
        "Every feature must represent information available BEFORE the snap. Post-snap columns like "
        "yards_gained, epa (expected points added), complete_pass, sack, etc. are strictly banned as "
        "current-play features. They CAN be used as features for PREVIOUS plays (via shift), since "
        "the coach knows what happened on the last play before calling the next one."
    )

    # =========================================================================
    # CHAPTER 3: FEATURES
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("3. Feature Engineering: What the Model Sees")

    pdf.body_text(
        "Each play is represented by two types of features: categorical (discrete categories "
        "like which team has the ball) and numerical (continuous values like yards to go). "
        "These are processed differently before being combined."
    )

    pdf.section_title("Categorical features (6 total)")
    pdf.body_text(
        "Categorical features are converted to integer indices and then embedded into dense "
        "vectors (like word embeddings in NLP). Each category gets its own learned embedding table."
    )

    pdf.subsection_title("down_idx (embedding dim: 16)")
    pdf.body_text(
        "Which down it is (1st, 2nd, 3rd, or 4th). This is arguably the single most "
        "important feature. On 4th down, teams almost always punt or kick a field goal. "
        "On 1st and 2nd down, they almost always pass or run. A 16-dimensional embedding "
        "lets the model learn a rich representation of each down's strategic meaning."
    )

    pdf.subsection_title("team_idx (embedding dim: 32)")
    pdf.body_text(
        "Which team has the ball (32 NFL teams). Different teams have very different play-calling "
        "tendencies -- some teams run 60% of the time, others pass 65%. The 32-dimensional "
        "embedding captures each team's offensive identity. The model learns that, for example, "
        "the Baltimore Ravens historically run more than the Kansas City Chiefs."
    )

    pdf.subsection_title("prev_play_type (embedding dim: 16)")
    pdf.body_text(
        "What the previous play in the drive was (pass, run, punt, field goal, or none/first "
        "play). This is a sequential feature -- it directly tells the model what just happened. "
        "After two consecutive runs, a pass becomes more likely. After a long pass completion, "
        "a quick run to keep the defense off-balance is common."
    )

    pdf.subsection_title("formation_idx (embedding dim: 8)")
    pdf.body_text(
        "Pre-snap offensive formation: shotgun/empty (1), under center (2), or pistol (3). "
        "Formation is a strong signal -- shotgun formations heavily favor passing. This data "
        "comes from nflverse participation data and is only available from 2016+. For older "
        "seasons, a missing indicator (has_participation) flags unavailability."
    )

    pdf.subsection_title("no_huddle_idx (embedding dim: 8)")
    pdf.body_text(
        "Whether the offense lined up in no-huddle (hurry-up). No-huddle offenses are almost "
        "exclusively passing situations -- the offense is trying to move fast, usually when "
        "trailing or in a two-minute drill."
    )

    pdf.subsection_title("qtr_idx (embedding dim: 8)")
    pdf.body_text(
        "Which quarter (1-4, plus overtime). Play-calling strategy shifts dramatically by "
        "quarter -- 4th quarter trailing teams pass much more, while leading teams run to "
        "burn clock. Quarter boundaries create discrete strategic regime changes."
    )

    pdf.ln(2)
    pdf.body_text(
        "Total categorical embedding dimension: 16 + 32 + 16 + 8 + 8 + 8 = 88 dimensions."
    )

    pdf.add_page()
    pdf.section_title("Numerical features (25 total)")
    pdf.body_text(
        "Numerical features are continuous values, each normalized to roughly [0, 1] or "
        "[-1, 1] range. They pass through BatchNorm and a small MLP before joining the "
        "categorical embeddings."
    )

    pdf.subsection_title("Situational features (pre-snap game state)")
    pdf.bullet("yards_to_go_norm -- yards needed for a first down (0-30, /30). 3rd-and-1 vs 3rd-and-15 completely changes the play call.")
    pdf.bullet("yard_line_norm -- field position (0-100, /100). At your own 5, you're conservative. At the opponent's 5, you're aggressive.")
    pdf.bullet("score_diff_norm -- point differential (-35 to +35, /35). Trailing teams pass more. Leading teams run to milk clock.")
    pdf.bullet("half_seconds_norm -- seconds left in the half (/1800). Urgency increases passing.")
    pdf.bullet("game_seconds_norm -- seconds left in the game (/3600). Late-game situations change everything.")
    pdf.bullet("timeouts_pos_norm -- offense timeouts remaining (/3). More timeouts = more flexibility.")
    pdf.bullet("timeouts_def_norm -- defense timeouts remaining (/3). Affects clock management strategy.")
    pdf.bullet("season_progress -- week / 22. Late-season games may differ in strategy.")
    pdf.bullet("goal_to_go -- binary flag: team is at the goal line. Dramatically changes distribution (no punts, more FG/run).")

    pdf.subsection_title("Pre-snap analytics (nflfastR model outputs)")
    pdf.bullet("wp -- win probability (0-1). nflfastR's pre-play estimate of the offense's chance to win. High wp = more conservative (run). Low wp = more aggressive (pass).")
    pdf.bullet("ep_norm -- expected points (-5 to 7, /7). How many points the current field position is 'worth'. Higher ep = closer to scoring = different play mix.")
    pdf.bullet("fg_prob -- field goal probability (0-1). nflfastR's estimate that the drive will end in a FG. Obviously spikes near the opponent's 30-yard line.")
    pdf.bullet("td_prob -- touchdown probability (0-1). Spikes in the red zone. Helps the model identify scoring opportunities.")

    pdf.subsection_title("Personnel and defensive alignment")
    pdf.bullet("n_rb_norm, n_te_norm, n_wr_norm -- number of RBs, TEs, and WRs on the field (/3, /4, /5). '11 personnel' (1RB, 1TE, 3WR) favors passing. '22 personnel' (2RB, 2TE) favors running.")
    pdf.bullet("defenders_in_box_norm -- pre-snap count of defenders near the line (/11). 8+ in the box = defense expects run = offense may audible to pass.")
    pdf.bullet("has_participation -- binary indicator for whether personnel data is available (only 2016+).")

    pdf.subsection_title("Weather and environment")
    pdf.bullet("temp_norm -- temperature ((T-32)/68). Cold weather reduces passing effectiveness.")
    pdf.bullet("wind_norm -- wind speed (/30). High wind hurts passing and field goals.")

    pdf.subsection_title("Sequential features (drive history)")
    pdf.bullet("prev_yards_norm -- yards gained on the previous play (/10). A big gain changes tempo. A loss creates urgency.")
    pdf.bullet("prev_success -- whether the previous play had positive EPA (binary). Success breeds aggression; failure breeds conservatism.")
    pdf.bullet("play_num_norm -- play number within the drive (/19). Longer drives tend to shift strategy.")
    pdf.bullet("drive_pass_ratio -- fraction of previous plays in this drive that were passes. A pass-heavy drive may shift to running.")
    pdf.bullet("cum_drive_yards_norm -- total yards gained in the drive so far (/100). A productive drive behaves differently from a stalled one.")

    # =========================================================================
    # CHAPTER 4: DRIVE SEQUENCES
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("4. Drive Sequences: Why Order Matters")

    pdf.body_text(
        "This is the key architectural decision that separates PlayFormer from prior work. "
        "Instead of treating each play as an independent data point, we group plays into "
        "drives and process each drive as a sequence."
    )

    pdf.section_title("What is a drive?")
    pdf.body_text(
        "In football, a 'drive' is a continuous series of plays by one team's offense, "
        "starting when they get the ball and ending when they score, punt, turn the ball "
        "over, or the half ends. A typical drive is 3-8 plays long, though some extend to "
        "15+ plays. The maximum sequence length in PlayFormer is capped at 20."
    )

    pdf.section_title("Why sequences matter")
    pdf.body_text(
        "Consider this drive: 1st-and-10 at the 25-yard line. A model that treats plays "
        "independently would give the same prediction regardless of what happened before. "
        "But context matters enormously:"
    )

    pdf.diagram_box("Example: Same situation, different histories", [
        "Drive A: Run(+3), Run(+2), Pass(+15) -> now 1st-and-10 at the 45",
        "  The offense has been balanced. Defense doesn't know what's coming.",
        "  Model should predict: ~55% pass, ~45% run",
        "",
        "Drive B: Pass(+8), Pass(+12), Pass(+5) -> now 1st-and-10 at the 45",
        "  Three straight passes. Defense expects another pass.",
        "  Smart OC might call a run. Model should predict: ~40% pass, ~60% run",
        "",
        "Drive C: Run(-2), Pass(inc), Run(+1), Punt, [new drive] -> 1st-and-10 at own 25",
        "  Fresh drive after a 3-and-out. Clean slate. ",
        "  Model should predict: ~55% pass, ~45% run (default tendencies)",
    ])

    pdf.body_text(
        "A non-sequential model cannot distinguish these scenarios -- it only sees "
        "'1st-and-10 at the 45' and gives the same prediction for all three. The "
        "Transformer's attention mechanism lets PlayFormer weigh each previous play's "
        "relevance when making the current prediction."
    )

    pdf.section_title("How drives become tensors")
    pdf.body_text(
        "The DriveDataset class (dataset.py) groups all plays by their drive, then converts "
        "each drive into fixed-size tensors:"
    )

    pdf.bullet("Each drive is a sequence of up to 20 plays (max_seq_len=20)")
    pdf.bullet("Shorter drives are padded with zeros and masked so the model ignores padding")
    pdf.bullet("Drives shorter than 2 plays are discarded (min_drive_len=2) -- single-play drives have no sequential context")
    pdf.bullet("cat_feats tensor: (batch, 20, 6) -- 6 categorical features per play")
    pdf.bullet("num_feats tensor: (batch, 20, 25) -- 25 numerical features per play")
    pdf.bullet("labels tensor: (batch, 20) -- the play type label for each position (-100 for padding)")
    pdf.bullet("padding_mask: (batch, 20) -- True where positions are padding")

    pdf.callout_box(
        "Key Design Choice: Predict at Every Position",
        "Unlike a classification model that produces one prediction per sequence, PlayFormer predicts "
        "the play type at EVERY position in the drive. Play 1 predicts with no history. Play 2 predicts "
        "with play 1 as context. Play 5 predicts with plays 1-4 as context. This is exactly like GPT's "
        "next-token prediction -- every position produces a prediction, but each can only attend to "
        "previous positions (causal masking). This means we get multiple training signals per drive."
    )

    # =========================================================================
    # CHAPTER 5: TRANSFORMER ARCHITECTURE
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("5. The Transformer Architecture")

    pdf.body_text(
        "PlayFormer uses a Transformer encoder with causal (autoregressive) masking. "
        "If you understand GPT, you understand PlayFormer's core -- the key difference "
        "is that instead of predicting the next word, it predicts the next play type."
    )

    pdf.section_title("Architecture overview")

    pdf.diagram_box("PlayFormer Architecture (simplified)", [
        "Input: Drive of T plays, each with 6 categorical + 25 numerical features",
        "",
        "  [cat_feats]                    [num_feats]                ",
        "      |                              |                      ",
        "  Embedding Tables              BatchNorm -> MLP(25->64)    ",
        "  (6 separate, concat to 88d)       |                      ",
        "      |                              |                      ",
        "      +------------ concat ----------+                      ",
        "                      |                                     ",
        "              Linear(152 -> 256)                            ",
        "                      |                                     ",
        "                  LayerNorm                                 ",
        "                      |                                     ",
        "          + Sinusoidal Positional Encoding                  ",
        "                      |                                     ",
        "             Transformer Encoder                            ",
        "             (4 layers, 4 heads,                            ",
        "              d_ff=1024, causal mask,                       ",
        "              post-norm, dropout=0.30)                      ",
        "                      |                                     ",
        "                  LayerNorm                                 ",
        "                      |                                     ",
        "              +-------+-------+                             ",
        "              |               |                             ",
        "         Action Head      Play Head                         ",
        "         (3-class)       (2-class)                          ",
        "       play/punt/FG      pass/run                           ",
        "              |               |                             ",
        "              +--- combine ---+                             ",
        "                      |                                     ",
        "            4-class output (pass/run/punt/FG)               ",
    ])

    pdf.section_title("Step 1: Feature embedding (PlayEmbedding)")
    pdf.body_text(
        "The embedding layer converts raw features into a 256-dimensional vector for each play. "
        "This happens in two parallel paths that are then concatenated and projected."
    )

    pdf.subsection_title("Categorical path")
    pdf.body_text(
        "Each categorical feature has its own embedding table (like a lookup dictionary). "
        "The down index (0-3) is looked up in a 4x16 table to produce a 16-dimensional "
        "vector. The team index (0-31) is looked up in a 32x32 table to produce a "
        "32-dimensional vector. All six embeddings are concatenated into an 88-dimensional vector."
    )
    pdf.body_text(
        "Intuitively, the embedding tables learn that '4th down' should be represented by "
        "a very different vector than '1st down', and that the Ravens should be represented "
        "differently from the Chiefs. The model learns these representations during training."
    )

    pdf.subsection_title("Numerical path")
    pdf.body_text(
        "The 25 numerical features first pass through BatchNorm (normalizes each feature to "
        "zero mean, unit variance across the batch), then through a small MLP: Linear(25 -> 64) "
        "followed by GELU activation. This produces a 64-dimensional vector."
    )
    pdf.body_text(
        "The BatchNorm is important: raw features have very different scales (win probability "
        "is 0-1, but score differential is -35 to +35). BatchNorm puts them all on equal footing "
        "so no single feature dominates. The MLP lets the model learn non-linear transformations "
        "of the numerical features -- for example, 'yards_to_go < 3 AND yard_line < 10' might "
        "be a strong field goal signal that's hard to capture as a linear combination."
    )

    pdf.add_page()
    pdf.subsection_title("Concatenation and projection")
    pdf.body_text(
        "The 88-dimensional categorical vector and 64-dimensional numerical vector are concatenated "
        "into a 152-dimensional vector, then projected through a linear layer to 256 dimensions "
        "(d_model). A final LayerNorm stabilizes the representation. The result: each play is now "
        "a 256-dimensional vector that encodes all of its features."
    )

    pdf.section_title("Step 2: Positional encoding")
    pdf.body_text(
        "The Transformer has no inherent sense of order -- it processes all positions in parallel. "
        "To tell it that play 1 comes before play 2, we add sinusoidal positional encodings: "
        "fixed patterns of sines and cosines at different frequencies that give each position a "
        "unique signature."
    )
    pdf.body_text(
        "For a drive of length 5, position 0 gets one pattern, position 1 gets a slightly "
        "different pattern, and so on. The model can learn to use these patterns to understand "
        "concepts like 'this is early in the drive' vs. 'this is late in the drive', and "
        "'this play is adjacent to the previous play' vs. 'this play is far from the first play'."
    )

    pdf.section_title("Step 3: Transformer encoder (the core)")
    pdf.body_text(
        "This is the heart of PlayFormer. The Transformer encoder consists of 4 identical layers, "
        "each containing two sub-components:"
    )

    pdf.subsection_title("Multi-head self-attention (4 heads, d_head=64)")
    pdf.body_text(
        "Self-attention is the mechanism that lets each play 'look at' every other play in the "
        "drive. For each play position, it computes:"
    )
    pdf.bullet("Query (Q): 'What am I looking for?' -- a 64-dim vector representing what information this play needs")
    pdf.bullet("Key (K): 'What do I contain?' -- a 64-dim vector representing what information this play offers")
    pdf.bullet("Value (V): 'What information do I have?' -- a 64-dim vector containing the actual content")
    pdf.ln(2)
    pdf.body_text(
        "The attention score between play i and play j is Q_i . K_j (dot product). High score means "
        "play i finds play j relevant. These scores become weights (via softmax) that determine how "
        "much of each play's Value vector gets mixed into the output."
    )
    pdf.body_text(
        "With 4 heads, this happens 4 times independently (each head uses 64 of the 256 dimensions). "
        "Each head can learn to attend to different things -- one head might learn 'attend to the "
        "previous play', another might learn 'attend to plays on the same down', etc."
    )

    pdf.callout_box(
        "Causal Masking: The Key Constraint",
        "PlayFormer uses a CAUSAL mask: play i can only attend to plays 0, 1, ..., i (itself and earlier). "
        "It CANNOT look at future plays. This is enforced by setting attention scores to negative infinity "
        "for future positions before the softmax. Without this, the model could cheat by looking at what "
        "happens next in the drive. With it, each prediction is based only on past and present context, "
        "exactly like a real coach making a play call."
    )

    pdf.add_page()
    pdf.subsection_title("Feed-forward network (FFN)")
    pdf.body_text(
        "After attention, each position's representation passes through a feed-forward network: "
        "Linear(256 -> 1024) -> GELU -> Linear(1024 -> 256). This is where the model applies "
        "non-linear transformations to the attention-mixed representations. The expansion to 1024 "
        "(4x the model dimension) gives the FFN capacity to learn complex feature interactions."
    )

    pdf.subsection_title("Post-norm and residual connections")
    pdf.body_text(
        "PlayFormer uses post-norm ordering: the output of each sub-layer is added to its input "
        "(residual connection), THEN layer-normalized. This means: output = LayerNorm(x + SubLayer(x))."
    )
    pdf.body_text(
        "The residual connection is critical -- it lets gradients flow directly from output to input "
        "through the addition, preventing the vanishing gradient problem in deep networks. LayerNorm "
        "after the addition keeps activations stable."
    )
    pdf.body_text(
        "Post-norm (vs. pre-norm) was found to work better in our experiments (F1 jumped +0.006 when "
        "switching from pre-norm to post-norm). The exact reason is debated in the literature, but "
        "post-norm tends to produce more stable training dynamics for smaller models."
    )

    pdf.section_title("Step 4: Final LayerNorm")
    pdf.body_text(
        "After all 4 Transformer layers, a final LayerNorm normalizes the output. Each play position "
        "now has a 256-dimensional vector that encodes: (a) its own features, (b) its position in the "
        "drive, and (c) contextual information from all previous plays, weighted by learned attention."
    )

    # =========================================================================
    # CHAPTER 6: DUAL-HEAD DESIGN
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("6. The Dual-Head Design")

    pdf.body_text(
        "This is one of PlayFormer's most important design choices. Instead of a single 4-class "
        "classifier, the model uses two separate classification heads that mirror how offensive "
        "play-calling actually works in football."
    )

    pdf.section_title("How real play-calling works")
    pdf.body_text(
        "An offensive coordinator doesn't choose between pass/run/punt/FG all at once. The "
        "decision is hierarchical:"
    )
    pdf.bullet("FIRST: Is this a 'real' play (pass or run), or a special teams play (punt or FG)?")
    pdf.bullet("THEN: If it's a real play, is it a pass or a run?")
    pdf.ln(2)
    pdf.body_text(
        "The first decision is mostly determined by down and field position (4th-and-8 at "
        "midfield = punt; 4th-and-2 at the 20 = field goal; anything else = real play). The "
        "second decision involves much more nuance -- personnel, formation, game script, "
        "tendencies, defensive alignment."
    )

    pdf.section_title("The two heads")

    pdf.subsection_title("Action Head: play vs. punt vs. field goal (3-class)")
    pdf.body_text(
        "Architecture: Linear(256 -> 128) -> GELU -> Dropout -> Linear(128 -> 3)"
    )
    pdf.body_text(
        "This head decides the TYPE of play: a real offensive play (pass or run, collapsed "
        "into one class), a punt, or a field goal. It's trained on ALL examples -- every "
        "play in every drive has an action label."
    )
    pdf.body_text(
        "This is the 'easier' decision. On 1st, 2nd, and 3rd down with reasonable yards to go, "
        "it's almost always 'play'. On 4th down, the model needs to decide between play "
        "(going for it), punt, or field goal based on field position and score."
    )

    pdf.subsection_title("Play Head: pass vs. run (2-class)")
    pdf.body_text(
        "Architecture: Linear(256 -> 128) -> GELU -> Dropout -> Linear(128 -> 128) -> GELU -> Dropout -> Linear(128 -> 2)"
    )
    pdf.body_text(
        "This head ONLY decides pass vs. run, and it ONLY trains on plays that are actually "
        "pass or run (punt and field goal examples get label -100, which means 'ignore'). "
        "This is critical: the pass/run decision is fundamentally different from the punt/FG "
        "decision, and mixing their gradients would hurt both."
    )
    pdf.body_text(
        "Notice this head is deeper (3 linear layers vs. 2 for the action head). Pass/run "
        "is the harder prediction -- it requires understanding formation, personnel, game "
        "script, tendencies, and sequential context. The extra depth gives it more capacity."
    )

    pdf.callout_box(
        "Why Separate Heads Help",
        "A single 4-class head would force the shared final layer to simultaneously represent "
        "'4th down at midfield = punt' AND 'shotgun formation with 3WR = pass'. These are very "
        "different decision boundaries. Separate heads let each specialize: the action head focuses "
        "on down/distance/field position, the play head focuses on formation/personnel/tendencies. "
        "The shared Transformer backbone provides the contextual features that both heads need."
    )

    # =========================================================================
    # CHAPTER 7: COMBINING THE HEADS
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("7. Combining the Heads: Joint Probability")

    pdf.body_text(
        "The two heads need to be combined into a single 4-class prediction. PlayFormer does "
        "this using the chain rule of probability:"
    )

    pdf.diagram_box("Probability decomposition", [
        "P(pass)       = P(play)       x P(pass | play)",
        "P(run)        = P(play)       x P(run  | play)",
        "P(punt)       = P(punt)                        ",
        "P(field_goal) = P(field_goal)                  ",
        "",
        "In log-space (for numerical stability):",
        "log P(pass) = log P(play) + log P(pass|play)",
        "log P(run)  = log P(play) + log P(run|play) ",
        "log P(punt) = log P(punt)                    ",
        "log P(FG)   = log P(FG)                      ",
    ])

    pdf.body_text(
        "Each head outputs logits, which are converted to log-probabilities via log_softmax. "
        "The action head gives log P(play), log P(punt), log P(FG). The play head gives "
        "log P(pass|play), log P(run|play). Adding log-probabilities is equivalent to "
        "multiplying probabilities (log(a*b) = log(a) + log(b))."
    )

    pdf.body_text(
        "The result is a 4-dimensional vector of combined log-probabilities. For classification "
        "(choosing the predicted class), we just take the argmax -- whichever class has the "
        "highest combined log-probability wins. For probability estimates, we apply softmax "
        "to convert back to a proper probability distribution."
    )

    pdf.callout_box(
        "Intuition: Conditional probability in action",
        "Say the model is 90% sure this is a 'real play' (not punt/FG), and given that it's a real "
        "play, it's 60% pass / 40% run. Then: P(pass) = 0.90 * 0.60 = 0.54, P(run) = 0.90 * 0.40 = "
        "0.36, P(punt) = 0.08, P(FG) = 0.02. This decomposition naturally handles the class imbalance: "
        "the action head can confidently say 'this is a play' without needing to also decide pass vs. run."
    )

    # =========================================================================
    # CHAPTER 8: TRAINING RECIPE
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("8. The Training Recipe")

    pdf.body_text(
        "The training configuration is the result of 146 experiments. Here's the final recipe "
        "and why each component matters."
    )

    pdf.section_title("Optimizer: AdamW")
    pdf.key_value("Optimizer", "AdamW (Adam with decoupled weight decay)")
    pdf.key_value("Peak learning rate", "2e-4")
    pdf.key_value("Weight decay", "1e-3")
    pdf.key_value("Betas", "(0.9, 0.95)")
    pdf.ln(2)
    pdf.body_text(
        "AdamW is the standard optimizer for Transformers. It maintains per-parameter running "
        "averages of gradients (momentum) and squared gradients (adaptive learning rate). "
        "Weight decay (1e-3) penalizes large weights to prevent overfitting. Betas=(0.9, 0.95) "
        "means the first moment (momentum) uses 90% of history and the second moment uses 95% -- "
        "slightly less aggressive than the default (0.9, 0.999), which was found to help."
    )

    pdf.section_title("Learning rate schedule: Warmup + Cosine Annealing")
    pdf.body_text(
        "The learning rate follows a two-phase schedule:"
    )
    pdf.bullet("Warmup (200 steps): LR ramps linearly from 0 to 2e-4. This prevents early training instability -- large random gradients with a high LR can push the model into a bad region.")
    pdf.bullet("Cosine annealing (remaining steps): LR smoothly decreases following a cosine curve from 2e-4 down to 1e-6. This lets the model explore broadly early, then fine-tune gently later.")
    pdf.ln(2)
    pdf.body_text(
        "With epochs=100, the cosine decay is very gradual, giving the model plenty of time "
        "to converge. Early stopping (patience=10) prevents wasted computation."
    )

    pdf.section_title("Loss function: Dual-head Focal Loss")
    pdf.body_text(
        "The total loss is the sum of two separate losses:"
    )
    pdf.body_text(
        "loss = action_loss + play_loss"
    )
    pdf.body_text(
        "Each uses Focal Loss (with gamma=0.0 in the final config, making it equivalent to "
        "standard cross-entropy). The class weights compensate for imbalance:"
    )

    pdf.subsection_title("Action head weights")
    pdf.body_text(
        "Computed as sqrt-inverse-frequency: play (90%) gets weight 1.05, punt (7.1%) gets "
        "weight 3.75, FG (2.9%) gets weight 5.87. This upweights the rare punt/FG classes "
        "so they contribute meaningfully to the gradient despite being uncommon."
    )

    pdf.subsection_title("Play head weights")
    pdf.body_text(
        "Power-1.1 inverse frequency: pass (58.2%) gets weight 0.91, run (41.8%) gets "
        "weight 1.11. This slightly boosts run's importance since the model naturally "
        "achieves higher pass accuracy (majority class effect)."
    )

    pdf.section_title("Mixed precision (AMP)")
    pdf.body_text(
        "Training uses PyTorch's automatic mixed precision: forward pass in float16 (faster, "
        "less memory), backward pass with loss scaling to prevent gradient underflow. This "
        "roughly halves VRAM usage and speeds up training with no measurable accuracy loss."
    )

    pdf.section_title("Gradient accumulation")
    pdf.body_text(
        "With batch_size=128 and gradient_accumulation_steps=2, the effective batch size is "
        "256. Gradients are accumulated over 2 mini-batches before each optimizer step. This "
        "gives more stable gradients without requiring more GPU memory."
    )

    pdf.section_title("Early stopping")
    pdf.body_text(
        "Training stops if validation macro F1 doesn't improve for 10 consecutive epochs "
        "(patience=10). The best checkpoint (highest val F1) is saved and used for evaluation. "
        "In practice, most runs peak around epoch 4-8 and stop by epoch 15-20."
    )

    # =========================================================================
    # CHAPTER 9: KEY TECHNIQUES
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("9. What Makes It Good: Key Techniques")

    pdf.body_text(
        "Three techniques, discovered through systematic experimentation, each provided "
        "meaningful F1 improvements. Together they boosted F1 from 0.852 to 0.863."
    )

    pdf.section_title("9.1 Post-norm Transformer (+0.006 F1)")
    pdf.body_text(
        "The original GPT paper used pre-norm: LayerNorm(x) -> SubLayer -> add residual. "
        "The original Transformer paper ('Attention is All You Need') used post-norm: "
        "SubLayer(x) -> add residual -> LayerNorm."
    )
    pdf.body_text(
        "PlayFormer switched from pre-norm to post-norm and gained +0.006 F1 -- one of the "
        "largest single improvements. The theory: post-norm applies normalization AFTER the "
        "residual addition, which constrains the output of each layer more tightly. For "
        "small models (4 layers), this extra constraint acts as regularization. Pre-norm is "
        "generally better for very deep models (50+ layers) because it helps with gradient "
        "flow, but for shallow models post-norm provides better training stability."
    )

    pdf.section_title("9.2 Exponential Moving Average / EMA (+0.003 F1)")
    pdf.key_value("EMA decay", "0.9995")
    pdf.ln(2)
    pdf.body_text(
        "EMA maintains a shadow copy of the model weights that is a running average of all "
        "past weight states. After each optimizer step, the shadow weights are updated:"
    )
    pdf.body_text(
        "shadow = 0.9995 * shadow + 0.0005 * current_weights"
    )
    pdf.body_text(
        "At evaluation time, the EMA shadow weights are used instead of the current weights. "
        "EMA acts as a temporal ensemble -- it smooths out the noisy oscillations of SGD, "
        "producing a model that is effectively an average of many training checkpoints."
    )
    pdf.body_text(
        "With a decay of 0.9995, the effective averaging window is about 2000 steps "
        "(1 / (1 - 0.9995) = 2000). This means the EMA model is a weighted average of the "
        "last ~2000 parameter updates, with exponentially decaying weights. It's like Stochastic "
        "Weight Averaging (SWA) but applied continuously during training."
    )

    pdf.callout_box(
        "Why EMA works so well here",
        "PlayFormer's training landscape is noisy -- small dataset shifts between epochs cause the "
        "validation F1 to fluctuate by 0.001-0.003. EMA smooths these fluctuations. It also provides "
        "implicit regularization: the averaged model is less likely to overfit to any single mini-batch's "
        "gradients. Combined with the finding that label smoothing became unnecessary after adding EMA, "
        "this suggests EMA provides a more effective form of regularization than explicit techniques."
    )

    pdf.add_page()
    pdf.section_title("9.3 R-Drop Consistency Regularization (+0.002 F1)")
    pdf.key_value("R-Drop alpha", "0.3")
    pdf.ln(2)
    pdf.body_text(
        "R-Drop (Regularized Dropout) is a simple but elegant technique. The idea: if we run "
        "the same input through the model twice, dropout produces different random masks each "
        "time, so the model gives slightly different predictions. R-Drop adds a penalty that "
        "forces these two predictions to be similar."
    )
    pdf.body_text(
        "Specifically, for each training batch, PlayFormer runs the forward pass twice (with "
        "different dropout masks). It then computes the symmetric KL divergence between the "
        "two output distributions and adds it to the loss:"
    )
    pdf.body_text(
        "total_loss = task_loss + 0.3 * KL(P1 || P2)"
    )
    pdf.body_text(
        "Where KL(P1 || P2) = 0.5 * (KL(P1 || P2) + KL(P2 || P1)) is the symmetrized KL "
        "divergence between the two forward pass outputs."
    )
    pdf.body_text(
        "Intuitively, R-Drop says: 'Your predictions should be robust to which specific neurons "
        "get dropped out. If dropping 30% of neurons in pattern A vs. pattern B gives very "
        "different answers, your model is relying too heavily on specific activation paths.' "
        "This forces the model to spread its knowledge across multiple pathways, making it "
        "more robust."
    )
    pdf.body_text(
        "The tradeoff is training speed -- each step requires two forward passes, roughly "
        "doubling compute. At alpha=0.3, the consistency penalty is moderate: strong enough "
        "to regularize but not so strong that it overwhelms the task loss."
    )

    pdf.section_title("9.4 Other contributing techniques")

    pdf.subsection_title("Dropout = 0.30")
    pdf.body_text(
        "A relatively high dropout rate (30% of neurons zeroed during training) provides "
        "strong regularization. This works synergistically with R-Drop -- more dropout means "
        "more diversity between forward passes, which gives R-Drop more signal to regularize."
    )

    pdf.subsection_title("No label smoothing (smoothing = 0.0)")
    pdf.body_text(
        "Counter-intuitively, removing label smoothing IMPROVED results once EMA was added. "
        "Label smoothing prevents the model from being too confident by replacing hard labels "
        "(1.0 for correct class) with soft labels (0.9 for correct, 0.033 for each wrong class). "
        "But EMA already provides similar regularization by averaging weights, making label "
        "smoothing redundant and slightly harmful (it reduces the sharpness of the training signal)."
    )

    pdf.subsection_title("No focal loss (gamma = 0.0)")
    pdf.body_text(
        "Focal loss down-weights easy examples to focus training on hard ones. With gamma=0, "
        "this is just standard cross-entropy. Focal loss helped in earlier configs but became "
        "unnecessary once EMA + R-Drop + high dropout provided sufficient regularization. "
        "The class weights alone handle the imbalance; focal loss on top over-regularized."
    )

    # =========================================================================
    # CHAPTER 10: FULL FORWARD PASS
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("10. The Full Forward Pass (Step by Step)")

    pdf.body_text(
        "Let's trace a single example through the entire model to see exactly what happens. "
        "Consider a drive on 3rd down with two previous plays."
    )

    pdf.diagram_box("Example input: 3-play drive", [
        "Play 0: 1st-and-10 at own 25, shotgun, 3WR, score tied, Q1",
        "        -> Actual: pass (completion for 8 yards)",
        "Play 1: 2nd-and-2 at own 33, under center, 2TE, score tied, Q1",
        "        -> Actual: run (gain of 5 yards, first down)",
        "Play 2: 1st-and-10 at own 38, shotgun, 3WR, score tied, Q1",
        "        -> Predict: ???  (this is what the model outputs)",
    ])

    pdf.section_title("Step 1: Feature extraction")
    pdf.body_text(
        "Each play becomes a vector of 6 categorical indices and 25 numerical values. "
        "For Play 2, the categorical features are: down_idx=0 (1st down), team_idx=17 "
        "(e.g., LAC), prev_play_type=2 (run), formation_idx=1 (shotgun), no_huddle_idx=0, "
        "qtr_idx=0 (Q1). The 25 numerical features encode yards to go, field position, "
        "score, time, etc."
    )

    pdf.section_title("Step 2: Embedding (152 -> 256 dimensions)")
    pdf.body_text(
        "The 6 categorical indices each look up their embedding table, producing vectors of "
        "dimensions 16+32+16+8+8+8 = 88. The 25 numerical values pass through BatchNorm "
        "and an MLP, producing a 64-dim vector. Concatenated: 152 dimensions. Projected: "
        "256 dimensions. After LayerNorm, each of the 3 plays is a 256-dim vector."
    )

    pdf.section_title("Step 3: Add positional encoding")
    pdf.body_text(
        "Play 0 gets the position-0 sinusoidal pattern added. Play 1 gets position-1. "
        "Play 2 gets position-2. Now the model can distinguish positions."
    )

    pdf.section_title("Step 4: Transformer (4 layers of attention + FFN)")
    pdf.body_text(
        "In each of the 4 layers, Play 2 attends to Play 0 and Play 1 (plus itself). "
        "The causal mask prevents Play 0 from seeing Play 1 or 2, and Play 1 from seeing Play 2."
    )
    pdf.body_text(
        "After 4 layers, Play 2's representation has been enriched with information from the "
        "entire drive history. The attention mechanism might learn: 'The previous play was a run "
        "that gained a first down (from Play 1) and the drive started with a pass (from Play 0). "
        "After a successful run, the offense often stays balanced.'"
    )

    pdf.section_title("Step 5: Classification heads")
    pdf.body_text(
        "Play 2's 256-dim representation goes to both heads:"
    )
    pdf.bullet("Action head predicts: P(play)=0.97, P(punt)=0.02, P(FG)=0.01 (1st-and-10 at the 38: almost certainly a real play)")
    pdf.bullet("Play head predicts: P(pass|play)=0.58, P(run|play)=0.42 (shotgun formation favors pass, but previous run success makes run plausible)")

    pdf.section_title("Step 6: Combine")
    pdf.body_text(
        "P(pass) = 0.97 x 0.58 = 0.563, P(run) = 0.97 x 0.42 = 0.407, P(punt) = 0.02, "
        "P(FG) = 0.01. Prediction: pass (56.3%). This aligns with real-world expectations -- "
        "1st-and-10 in shotgun is a slight pass lean, but not overwhelming."
    )

    # =========================================================================
    # CHAPTER 11: RESULTS
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("11. Results and What They Mean")

    pdf.section_title("Final performance")

    pdf.diagram_box("Best model metrics (commit 056a596)", [
        "Metric                Value     What it means",
        "------------------------------------------------------------",
        "val_macro_f1           0.8630    Average F1 across all 4 classes",
        "val_accuracy           0.7590    Overall correct predictions",
        "val_pass_accuracy      0.7326    73.3% of actual passes correctly predicted",
        "val_run_accuracy       0.7407    74.1% of actual runs correctly predicted",
        "val_punt_accuracy      0.9915    99.1% of actual punts correctly predicted",
        "val_field_goal_acc     0.9982    99.8% of actual FGs correctly predicted",
        "peak_vram_mb           293.9     GPU memory used (of 8GB limit)",
    ])

    pdf.section_title("Understanding the numbers")

    pdf.subsection_title("Why punt/FG are near-perfect")
    pdf.body_text(
        "Punt and field goal are easy to predict because they're heavily determined by a few "
        "features: down (almost always 4th), field position (punts at midfield, FGs near the "
        "30), and score differential. There's very little ambiguity -- when it's 4th-and-8 at "
        "your own 40, you punt. Period. The model learns these rules almost perfectly."
    )

    pdf.subsection_title("Why pass/run are harder")
    pdf.body_text(
        "Pass vs. run is where the real challenge lies. Unlike punt/FG, the pass/run decision "
        "depends on dozens of factors: formation, personnel, defensive alignment, game script, "
        "coaching tendencies, down-and-distance, time remaining, and more. And there's inherent "
        "unpredictability -- even the defense can't reliably predict pass vs. run, which is the "
        "whole point of offensive play-calling."
    )
    pdf.body_text(
        "73-74% accuracy on pass/run means the model captures the broad tendencies (teams pass "
        "more on 3rd-and-long, run more with a lead) but misses the play-to-play variability "
        "that makes football unpredictable. This is consistent with the published state of the "
        "art for binary pass/run prediction (71-77% in academic papers)."
    )

    pdf.subsection_title("Why macro F1 instead of accuracy")
    pdf.body_text(
        "Accuracy alone is misleading with class imbalance. A model that always predicts 'pass' "
        "gets ~55% accuracy for free. Macro F1 computes the F1 score for each class separately "
        "and averages them equally, so punt (7% of plays) counts as much as pass (55%). This "
        "forces the model to do well on ALL classes, not just the majority class."
    )

    pdf.section_title("Progression of key improvements")

    pdf.diagram_box("Improvement trajectory (kept experiments only)", [
        "F1       Delta   Technique",
        "-------  ------  -------------------------------------------",
        "0.8431   --      Baseline (FT-Transformer + CE loss)",
        "0.8504   +0.007  Added fg_prob, td_prob from nflfastR",
        "0.8126   RESET   New baseline: 2016+ data, personnel features",
        "0.8520   +0.039  Dual-head + inverse-freq weights + param LRs",
        "0.8575   +0.006  Post-norm Transformer (norm_first=False)",
        "0.8614   +0.004  EMA (decay=0.9995) + longer cosine schedule",
        "0.8630   +0.002  R-Drop (alpha=0.3) + dropout=0.30",
    ])

    # =========================================================================
    # CHAPTER 12: INTUITION
    # =========================================================================
    pdf.add_page()
    pdf.chapter_title("12. Intuition: Why This Works")

    pdf.body_text(
        "Let's step back from the technical details and build intuition for why PlayFormer "
        "achieves strong results."
    )

    pdf.section_title("12.1 The right inductive bias")
    pdf.body_text(
        "PlayFormer's architecture matches the structure of the problem:"
    )
    pdf.bullet(
        "Drives are sequences -> Transformer processes sequences. The causal mask matches "
        "the temporal structure of football: you can only use past information."
    )
    pdf.bullet(
        "Play-calling is hierarchical -> Dual-head matches the decision tree. Real OCs "
        "first decide 'play or kick', then 'pass or run'. The model mirrors this."
    )
    pdf.bullet(
        "Features have different types -> Categorical embeddings + numerical MLPs handle "
        "each type appropriately, rather than forcing everything into one representation."
    )

    pdf.section_title("12.2 The right regularization")
    pdf.body_text(
        "The biggest risk in a model like this is overfitting -- memorizing training patterns "
        "that don't generalize. PlayFormer uses four layers of defense against this:"
    )
    pdf.bullet("High dropout (0.30): Forces the model to be robust to missing activations")
    pdf.bullet("EMA (0.9995): Smooths the model over ~2000 optimization steps, creating a temporal ensemble")
    pdf.bullet("R-Drop (0.3): Forces consistency across different dropout masks, spreading knowledge across pathways")
    pdf.bullet("Weight decay (1e-3): Penalizes large weights, keeping the model from over-specializing")
    pdf.ln(2)
    pdf.body_text(
        "These techniques are complementary, not redundant. Dropout creates diversity, R-Drop "
        "regularizes that diversity, EMA averages over time, and weight decay constrains magnitude. "
        "Together they produced a model that generalizes well despite seeing limited data per class."
    )

    pdf.section_title("12.3 What the model actually learns")
    pdf.body_text(
        "Based on the feature importance and experimental results, the model likely learns these "
        "patterns (roughly in order of importance):"
    )
    pdf.bullet("Down is king: 4th down -> punt/FG, everything else -> play. This alone explains most of the punt/FG accuracy.")
    pdf.bullet("Field position determines kick type: 4th down + opponent's 30-yd line = FG; 4th down + own territory = punt.")
    pdf.bullet("Game script drives pass/run ratio: trailing -> pass; leading -> run. Score differential is a top feature.")
    pdf.bullet("Formation signals intent: shotgun strongly predicts pass; under center leans run.")
    pdf.bullet("Personnel reveals the plan: 3+ WRs -> pass; 2+ TEs/RBs -> run.")
    pdf.bullet("Time pressure forces passing: low half_seconds_remaining -> pass-heavy.")
    pdf.bullet("Sequential patterns matter: after consecutive passes, a run becomes more likely (and vice versa). This is where the Transformer adds value over non-sequential models.")
    pdf.bullet("nflfastR probabilities add context: fg_prob and td_prob encode field position + game state into calibrated signals that help the model distinguish scoring-range decisions.")

    pdf.section_title("12.4 Where the model fails")
    pdf.body_text(
        "Understanding failure modes is as important as understanding successes:"
    )
    pdf.bullet(
        "Unpredictable play-calling: Some coaches deliberately randomize. A creative play call "
        "on 3rd-and-1 (deep pass instead of QB sneak) is correct football but unpredictable."
    )
    pdf.bullet(
        "Novel situations: Rule changes, new offensive schemes, and personnel mismatches create "
        "situations the model hasn't seen. The 2006-2022 training data doesn't fully represent "
        "the 2024 NFL."
    )
    pdf.bullet(
        "Team-specific tendencies: The model learns a single team embedding per franchise, but "
        "coaching changes (a new OC) can completely change a team's play-calling identity "
        "between seasons."
    )
    pdf.bullet(
        "4th down decisions: While punt/FG prediction is near-perfect, predicting when a team "
        "will GO FOR IT on 4th down (instead of kicking) is the hardest decision. It depends "
        "heavily on coaching philosophy, which varies dramatically."
    )

    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 10)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(0, 5.5,
        "This document covers the PlayFormer architecture, training methodology, and experimental results "
        "as of commit 056a596 (best model: F1=0.863). For the full experiment log, see results.tsv. "
        "For paper-submission readiness items, see todolist/paper-readiness-fixes.md."
    )

    return pdf


if __name__ == "__main__":
    pdf = build_pdf()
    pdf.output("write-ups/playformer-deep-dive.pdf")
    print("PDF generated: write-ups/playformer-deep-dive.pdf")
