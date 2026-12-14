"""Build the English assessment report from the recorded final Colab results.

Run: python build_report.py --image candidate_december.png --output spotter_report.docx
Requires python-docx. Tables deliberately preserve the recorded notebook run;
the separate local rerun is identified explicitly rather than mixed into them.
"""
from pathlib import Path
import argparse
from docx import Document
from docx.enum.section import WD_SECTION_START, WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


def shade(cell, fill):
    el = OxmlElement('w:shd')
    el.set(qn('w:fill'), fill)
    cell._tc.get_or_add_tcPr().append(el)


def hyperlink(paragraph, text, url):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    rid = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement('w:hyperlink')
    link.set(qn('r:id'), rid)
    run = OxmlElement('w:r')
    props = OxmlElement('w:rPr')
    color = OxmlElement('w:color'); color.set(qn('w:val'), '00505B')
    under = OxmlElement('w:u'); under.set(qn('w:val'), 'single')
    props.extend([color, under]); run.append(props)
    t = OxmlElement('w:t'); t.text = text; run.append(t)
    link.append(run); paragraph._p.append(link)


def build(output, image):
    doc = Document()
    doc.core_properties.title = 'Freight Rate Prediction — Validation and Final Model'
    doc.core_properties.author = 'Miguel A. Arnold B.'
    doc.core_properties.subject = 'Spotter Machine Learning Engineer assessment'
    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'; normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    for name, size in [('Title', 19), ('Heading 1', 15), ('Heading 2', 12)]:
        s = doc.styles[name]; s.font.name = 'Times New Roman'
        s.font.size = Pt(size); s.font.color.rgb = RGBColor(0, 0, 0)
        s.font.bold = True
        fonts = s._element.get_or_add_rPr().find(qn('w:rFonts'))
        if fonts is not None:
            for attr in ['asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme', 'csTheme']:
                fonts.attrib.pop(qn('w:' + attr), None)
            for attr in ['ascii', 'hAnsi', 'eastAsia', 'cs']:
                fonts.set(qn('w:' + attr), 'Times New Roman')
        s.paragraph_format.space_before = Pt(10 if name != 'Title' else 0)
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.keep_with_next = True
        if s._element.pPr is not None:
            for border in list(s._element.pPr.findall(qn('w:pBdr'))):
                s._element.pPr.remove(border)

    def page_settings(section, landscape=False):
        section.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
        section.page_width = Inches(11 if landscape else 8.5)
        section.page_height = Inches(8.5 if landscape else 11)
        section.top_margin = section.bottom_margin = Inches(1)
        section.left_margin = section.right_margin = Inches(1)
        section.header_distance = section.footer_distance = Inches(.45)

    page_settings(doc.sections[0])
    foot = doc.sections[0].footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    foot.add_run('Miguel A. Arnold B.  |  ')
    fld = OxmlElement('w:fldSimple'); fld.set(qn('w:instr'), 'PAGE')
    foot._p.append(fld)
    for r in foot.runs: r.font.size = Pt(9)

    def p(text='', small=False):
        par = doc.add_paragraph(text)
        if small:
            for r in par.runs: r.font.size = Pt(10)
            par.paragraph_format.line_spacing = 1.05
            par.paragraph_format.space_after = Pt(5)
        return par

    def h(text, level=1): doc.add_heading(text, level)

    def table(headers, rows, widths, font=10):
        t = doc.add_table(rows=1, cols=len(headers))
        t.autofit = False
        t.style = 'Table Grid'
        for c, w in zip(t.columns, widths): c.width = Inches(w)
        for c, w, label in zip(t.rows[0].cells, widths, headers):
            c.width = Inches(w); c.text = label; shade(c, 'E7EDEF')
        repeat = OxmlElement('w:tblHeader')
        t.rows[0]._tr.get_or_add_trPr().append(repeat)
        for row_values in rows:
            cells = t.add_row().cells
            for c, w, val in zip(cells, widths, row_values):
                c.width = Inches(w); c.text = str(val)
        for idx, row in enumerate(t.rows):
            no_split = OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(no_split)
            for j, cell in enumerate(row.cells):
                for par in cell.paragraphs:
                    par.paragraph_format.space_after = Pt(3)
                    par.paragraph_format.space_before = Pt(3)
                    par.paragraph_format.line_spacing = 1.0
                    numeric_header = any(token in headers[j] for token in ['MAE', 'RMSE', 'WAPE', 'MdAPE', 'Bias', 'R²', 'ΔMAE', '95% CI', 'DM ', 'Holm', 'Brier', 'Coverage', 'Width', 'Pinball', 'May–Jun $', 'Jul–Aug $', 'Sep–Oct $', 'Train / eval', 'Positive weights', 'Absolute negative'])
                    if j > 0 and numeric_header: par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    for r in par.runs:
                        r.font.name = 'Times New Roman'; r.font.size = Pt(font)
                        r.bold = idx == 0
        # Consistent light borders; retain a clear table hierarchy.
        borders = OxmlElement('w:tblBorders')
        for edge in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
            el = OxmlElement('w:' + edge)
            el.set(qn('w:val'), 'single'); el.set(qn('w:sz'), '4'); el.set(qn('w:color'), 'C9D2D5')
            borders.append(el)
        t._tbl.tblPr.append(borders)
        p('').paragraph_format.space_after = Pt(0)
        return t

    def newpage(title):
        doc.add_page_break(); h(title)

    # PAGE 1: business outcome and an honest validation design.
    doc.add_heading('Freight Rate Prediction', 0)
    p('Validation, model comparison and final submission')
    p('Miguel A. Arnold B.  •  14 December 2026', small=True)
    h('The result')
    p('I selected Smooth + route + residual. It combines a robust price curve, a regularized route adjustment and a small residual correction. On the recorded September–October comparison, it reached an MAE of $96.65, WAPE of 4.04% and median absolute percentage error of 1.48%. Its MAE was 57.81% below the baseline.')
    p('The advantage over the other finalists is much smaller: $0.33–$1.07 per load in MAE. I chose this model for its consistent absolute-error improvement in the two later comparisons, not because it clearly separates the finalists on every metric. RMSE remains close to $631 across the top five.')
    p('All primary tables in this report describe the recorded final Colab run. A separately identified local rerun confirms the winner with small numerical differences; these runs are not combined in one table.', small=True)
    h('Data and split')
    p('I used 48,000 labeled loads from January through October 2025 for development. The 12,000 November–December loads have no available target values. I predicted every requested load and all 31 fixed-input December rows after refitting on the complete labeled dataset.')
    table(['Purpose', 'Training period', 'Evaluation period', 'Train / eval loads'], [
        ['Early control', 'Jan–Apr 2025', 'May–Jun 2025', '19,110 / 9,696'],
        ['Selection', 'Jan–Jun 2025', 'Jul–Aug 2025', '28,806 / 9,671'],
        ['Retrospective comparison', 'Jan–Aug 2025', 'Sep–Oct 2025', '38,477 / 9,523'],
    ], [1.4, 1.6, 1.6, 1.9], 10)
    p('These chronological splits respect the direction of the deployment problem: learn from earlier loads and predict later loads. However, September–October was viewed during the broader exploration. I treat it as a retrospective comparison, not an untouched final test. The early control also exposes substantial temporal instability.')
    par = p('Source: ', small=True)
    hyperlink(par, 'final development notebook', 'https://colab.research.google.com/drive/1_v3yGu_TWs_zur0FDCZJ_tuGlDlX-DXa')
    par.add_run('. The assessment requires a validation description and the fixed December chart; both are included here.')

    # PAGE 2: verified EDA anomalies, with the weight hypothesis made explicit.
    newpage('Data anomalies and the correction I used')
    p('The EDA found problems in shipment weight and a suspicious city coordinate. I kept these issues separate: the weight issue led to an explicit transformation, while the coordinate issue remains a documented limitation of the supplied geography.')
    weight_heading = doc.add_heading('Negative weights: a sign-error hypothesis', level=2)
    for run in weight_heading.runs: run.underline = True
    p('The labeled data contains 292 negative weights (0.6083%), 300 missing weights (0.6250%) and 47,408 positive weights. The unlabeled validation data contains another 145 negative and 165 missing weights. Negative shipment weights are not physically meaningful, so I investigated their magnitudes rather than treating them as valid values.')
    table(['Summary, in pounds', 'Positive weights', 'Absolute negative weights'], [
        ['Mean', '31,415.359', '31,724.195'],
        ['Standard deviation', '7,994.903', '8,262.536'],
        ['Median', '31,493.5', '31,821.5'],
        ['25th percentile', '25,922.0', '25,928.5'],
        ['75th percentile', '37,063.0', '37,284.25'],
        ['Minimum–maximum', '5,000–47,500', '5,000–47,500'],
    ], [2.3, 2.1, 2.1], 10)
    p('The mean and standard deviation, together with the quantiles and common range, place the absolute negative values on a similar scale to the positive observations. This supports a possible manual sign-entry error. The medians are close, not identical. The summaries do not establish how the errors occurred.')
    p('The apparent “convergence” was only a visual observation from the histogram overlay. I did not run a formal distribution-equality or convergence test, and I did not test convergence as sample size increases. I used the visual similarity together with these descriptive statistics to motivate a working assumption: apply abs(weight), then impute missing values using equipment-specific medians learned from the outer training period. This is an assumed sign correction, not a proven data-generating mechanism.')
    h('Philadelphia’s coordinate is displaced', 2)
    coordinate_par = p('For example, TR-000002 lists Philadelphia as delivery city at (39.22317, −72.96710). The ')
    hyperlink(coordinate_par, 'U.S. DOT city reference', 'https://www.itskrs.its.dot.gov/node/193502')
    coordinate_par.add_run(' is (39.95, −75.16). The suspect mapping is a city-level anomaly, not just one isolated load: it appears in 1,905 labeled loads and 461 validation loads. TR-000003 is another example, on pickup.')
    p('I flagged the coordinate rather than silently replacing it. The final pipeline leaves the supplied coordinates and distances unchanged. Known cities enter the price model through their names; coordinates are used only for the nearest-known-city fallback for new cities. The questionable Philadelphia anchor can therefore affect that fallback, and verified city coordinates are a clear next data-quality improvement.', small=True)

    # PAGE 3: method, preprocessing and hyperparameters.
    newpage('How the final model works')
    p('I start with a smooth model of log price. Natural splines describe distance and weight, while equipment, cities, weekday and month describe systematic differences. The Huber loss limits the influence of extreme observations. The model is then adjusted for directed routes and for small nonlinear patterns left in the residuals.')
    h('Three stages', 2)
    table(['Stage', 'What I fit', 'Main settings'], [
        ['Smooth base', 'Huber regression on log rate; natural spline and categorical terms', '5 spline knots; quantiles 5–95%; ridge λ = 1; Huber δ = 0.05; 25 IRLS iterations'],
        ['Route correction', 'Training log residuals aggregated by pickup → delivery', 'Residuals clipped to ±0.4; effect = residual sum / (route count + 60); unseen route = 0'],
        ['Residual correction', 'Histogram gradient boosting on cross-fitted log residuals', 'Absolute-error loss; 180 iterations; learning rate 0.04; 7 leaves; minimum leaf 150; L2 = 10; seed 42'],
    ], [1.0, 2.35, 3.15], 10)
    p('The last correction is clipped to ±0.10 log units, with intensity 1.0, so it changes the base prediction by roughly −9.5% to +10.5%. Training weights are base prediction / median base prediction, clipped to [0.25, 4]. Early stopping is disabled. Equipment–distance interactions let the main price curve vary by equipment.', small=True)
    h('Data preparation and safeguards', 2)
    p('I preserve the labeled rows rather than removing expensive loads as outliers. Missing weights use training-period medians by equipment. Negative weights are converted to absolute values as a sign-error hypothesis; this is a modeling assumption, not a verified correction. The holdout periods do not set these medians.')
    p('The model uses pickup, delivery, distance, equipment, weight and date. I excluded quote_signal because its relationship changes across months, and market_index because of its shift and absence from the fixed December inputs. Proxy city coordinates are used only to map new cities to nearby known cities; they are not precise load-level geocodes.')
    h('Residual fitting and limits', 2)
    p('Within each outer training block, I create three shuffled, month-stratified folds for base-model residuals. The residual targets are centered by their held-out month median inside that training block. Imputation medians are also shared within the outer training block. This keeps the outer evaluation targets outside training, but it is not a strictly forward-in-time inner validation design.')
    p('Unknown future month effects use the average fitted training-month effect. With less than one year of labeled history, I cannot identify a reliable annual cycle or a specific Christmas effect.', small=True)

    # PAGE 4: all point metrics, chronological MAE, and segments.
    newpage('Point forecasts: the final five')
    p('I use MAE as my primary model-selection criterion because it expresses a typical absolute pricing error in dollars. The supplied assessment does not identify the evaluator’s hidden ranking metric. WAPE is total absolute error divided by total actual rate; positive bias below means actual minus predicted, or underprediction.')
    table(['Model', 'MAE $', 'RMSE $', 'WAPE %', 'MdAPE %', 'Bias $', 'R²'], [
        ['Smooth + route + residual', '96.6475', '630.7244', '4.0397', '1.4766', '52.2313', '0.8292'],
        ['Smooth + route', '96.9807', '630.7238', '4.0536', '1.4980', '51.9426', '0.8292'],
        ['M5 + residual', '97.0072', '630.6858', '4.0547', '1.4841', '52.1213', '0.8292'],
        ['M5: M4 spline + route', '97.4718', '630.7316', '4.0741', '1.5157', '52.1460', '0.8292'],
        ['M4 spline + residual', '97.7220', '630.8571', '4.0846', '1.5097', '52.2045', '0.8291'],
        ['Baseline', '229.0966', '670.6600', '9.5758', '6.8014', '−40.9286', '0.8069'],
    ], [1.85, .79, .82, .78, .79, .77, .7], 9)
    p('September–October 2025; 9,523 loads. Recorded notebook values. M4 uses separate spline fits for three weight groups; M5 adds a regularized route correction. The smooth model shares a continuous weight response. All five receive the same temporal evaluation.', small=True)
    h('MAE across the three time periods', 2)
    table(['Model', 'May–Jun $', 'Jul–Aug $', 'Sep–Oct $'], [
        ['Smooth + route + residual', '195.844', '101.675', '96.647'],
        ['M5 + residual', '195.966', '101.939', '97.007'],
        ['Smooth + route', '195.681', '102.061', '96.981'],
        ['M4 spline + residual', '195.860', '102.274', '97.722'],
        ['M5: M4 spline + route', '195.644', '102.521', '97.472'],
        ['Baseline', '206.184', '222.731', '229.097'],
    ], [2.75, 1.25, 1.25, 1.25], 10)
    p('The selected model is best on the later two periods but not on the early control. The sharp change in absolute error and bias across periods argues for monitoring drift, not assuming a single score will hold indefinitely.')
    h('Where the improvement holds', 2)
    p('In September–October the selected model has the lowest MAE among the finalists in all three distance groups: $45.92, $77.63 and $166.37 from short to long. It also leads for Dry Van ($95.32) and Reefer ($100.96). Smooth + route is better for Flatbed: $94.26 versus $94.83. I therefore do not claim that the winner dominates every segment.')
    p('RMSE is sensitive to large errors and barely separates the finalists. The common positive bias of about $52 also remains material. Robust log fitting and the upper price tail can contribute, but the shared shift and tail behavior need further diagnosis; this bias is not evidence of a guaranteed conditional-median estimate.', small=True)

    # PAGE 5: statistical evidence, consistent comparison family.
    newpage('How strong is the difference?')
    p('I compare paired predictions for the same loads. Negative ΔMAE means the selected model is better. Confidence intervals use 4,000 circular bootstrap resamples of seven-day blocks, preserving loads within each day. Diebold–Mariano (DM) tests use daily mean loss differences and a seven-lag Bartlett HAC variance estimate with normal-reference p-values.')
    p('Holm adjustment is applied separately for each period and loss type to five comparisons: the selected model against the four other finalists plus the baseline. The tables below show the four finalist comparisons from that family. The bootstrap intervals are marginal, not simultaneous.', small=True)
    h('July–August selection', 2)
    table(['Compared with', 'ΔMAE $', '95% CI $', 'DM abs', 'Holm p abs', 'DM sq', 'Holm p sq'], [
        ['M5 + residual', '−0.2639', '[−0.4862, −0.0464]', '−2.3460', '0.0190', '−0.4782', '1.0000'],
        ['Smooth + route', '−0.3854', '[−0.6496, −0.0900]', '−2.6591', '0.0157', '−0.9002', '1.0000'],
        ['M4 spline + residual', '−0.5990', '[−0.8748, −0.3115]', '−3.8796', '0.0003', '0.0514', '1.0000'],
        ['M5: M4 spline + route', '−0.8451', '[−1.1929, −0.5028]', '−4.5965', '<0.00005', '−1.5452', '0.4891'],
    ], [1.45, .65, 1.35, .75, .8, .7, .8], 9)
    h('September–October retrospective comparison', 2)
    table(['Compared with', 'ΔMAE $', '95% CI $', 'DM abs', 'Holm p abs', 'DM sq', 'Holm p sq'], [
        ['M5 + residual', '−0.3597', '[−0.5304, −0.1912]', '−4.2710', '<0.00005', '0.4114', '1.0000'],
        ['Smooth + route', '−0.3332', '[−0.4826, −0.1852]', '−4.6021', '<0.00005', '−0.0149', '1.0000'],
        ['M4 spline + residual', '−1.0745', '[−1.3128, −0.8285]', '−8.4846', '<0.00005', '−1.0412', '1.0000'],
        ['M5: M4 spline + route', '−0.8243', '[−1.0285, −0.6037]', '−7.3372', '<0.00005', '−0.1003', '1.0000'],
    ], [1.45, .65, 1.35, .75, .8, .7, .8], 9)
    p('The recorded absolute-loss comparisons support the small MAE advantage in both later periods. Squared-loss tests cannot distinguish the selected model from the other finalists at 5%. A non-significant result does not establish equivalence.')
    p('These are exploratory, conditional comparisons after substantial model development. Daily aggregation and block resampling address short-range dependence, but 61–62 days provide limited evidence, and Holm adjustment does not correct the full history of feature and model searches. I would reserve a new, untouched period before making a stronger generalization claim.')

    # PAGE 6: probabilistic metrics and rejected extensions.
    newpage('Probability diagnostics and extra experiments')
    p('The point prediction is the submission. I also inspect probability forecasts derived from the empirical log-residual distribution. The binary event is an expensive load: actual dollars per mile above the 75th percentile of January–August training data, approximately $2.339 per mile.')
    table(['Model', 'Brier ↓', 'Brier skill ↑', 'Coverage 80%', 'Width $ ↓', 'Pinball q10 ↓', 'Pinball q90 ↓'], [
        ['Smooth + route + residual', '0.0370', '0.8122', '87.92%', '156.4837', '22.8328', '50.9180'],
        ['M5 + residual', '0.0372', '0.8111', '87.78%', '156.9256', '22.9362', '50.9321'],
        ['Smooth + route', '0.0370', '0.8118', '87.75%', '157.5558', '22.9592', '50.9727'],
        ['M4 spline + residual', '0.0377', '0.8086', '87.46%', '158.6197', '23.0530', '51.0750'],
        ['M5: M4 spline + route', '0.0375', '0.8097', '87.55%', '159.3421', '23.0647', '51.0516'],
        ['Baseline', '0.1788', '0.0917', '79.42%', '692.1419', '43.0035', '94.2156'],
    ], [1.75, .65, .75, .8, .85, .85, .85], 9)
    p('September–October recorded diagnostics. Brier skill = 1 − model Brier / climatology Brier. The recorded climatology benchmark is 0.1969; observed event frequency is 26.9%. Width and pinball losses are in dollars. Brier is a probability-event metric, not a direct regression error.', small=True)
    p('The selected model has the best recorded Brier skill, narrowest mean interval and lowest pinball losses in this group. Its Brier score ties Smooth + route at four-decimal display precision. Coverage near 88% exceeds the nominal 80%, so these intervals are conservative in this comparison rather than precisely calibrated.')
    p('Calibration residuals come from a January–June model evaluated in July–August; I transfer that residual distribution to models refitted through August. This is a useful diagnostic, but it does not provide a formal coverage guarantee for the refitted model or future market conditions.')
    h('Why I kept the simpler winning extension', 2)
    table(['Additional hypothesis', 'Jul–Aug ΔMAE $', 'Sep–Oct ΔMAE $', 'Decision'], [
        ['H1: smooth + residual, no route', '+0.2537', '+0.6517', 'Worse in both periods'],
        ['H2: hierarchical route + residual', '+0.2021', '+0.0301', 'No demonstrated improvement'],
        ['H3: average of winner and M5 + residual', '+0.0641', '+0.1054', 'No demonstrated improvement'],
    ], [2.45, 1.15, 1.15, 1.75], 10)
    p('Here ΔMAE = alternative minus selected model. H2 adds another route-shrinkage setting; its September–October interval [−$0.2146, +$0.2611] includes zero (Holm p = 0.8806). H3 is worse in that period (interval [+$0.0191, +$0.1959], Holm p = 0.0350), but the July–August difference is not significant (p = 0.1699). These results do not justify replacing the winner. H2’s slightly lower median percentage error alone does not overturn the chosen MAE criterion.', small=True)

    # PAGE 7: supplied official chart in a readable landscape section.
    sec = doc.add_section(WD_SECTION_START.NEW_PAGE); page_settings(sec, True)
    h('December 2025: fixed inputs, changing date')
    p('The supplied December chart below belongs to the recorded final notebook run. I include the original image without changing its values or design. The submitted CSV files come from the pinned local rerun, whose matching scorer chart is included separately in the repository.')
    doc.add_picture(str(image), width=Inches(9))
    p('Figure 1. Supplied scorer chart. Lexington → Fort Wayne; 360 miles; Dry Van; 32,000 lb. Only the date changes.', small=True)
    p('The recorded December predictions shown above range from $818.15 to $836.54, with a mean of $827.05. The submitted local rerun ranges from $819.02 to $837.65, with a mean of $828.02. The supplied image therefore does not exactly match the submitted CSV. The repository’s scorer_results/candidate_december.png is the matching chart for those CSV files.')
    p('Both runs show the learned weekday pattern. There is no estimated Christmas-specific adjustment and no observed December target series on either chart.', small=True)
    p('For context, the 21 labeled Dry Van loads on this route have a median rate of $807.89 and median weight of 26,829 lb. The December scenario is heavier, so this historical median is a plausibility check rather than a matched counterfactual or an accuracy benchmark.')
    p('The supplied score.py validates the prediction-file structure and creates the chart. It does not reveal or calculate candidate-accessible validation-label accuracy. Final hidden-label metrics remain with Spotter.', small=True)

    # PAGE 8: deliverables, reproducibility and deployment limits.
    sec = doc.add_section(WD_SECTION_START.NEW_PAGE); page_settings(sec)
    h('Reproduction and final checks')
    par = p('The code, notebooks, dependencies and complete run instructions are in ')
    hyperlink(par, 'github.com/Miguithub/Spotter', 'https://github.com/Miguithub/Spotter')
    par.add_run('. The branch history preserves the original development and the two experimental lines before the integrated and final versions.')
    p('The final workflow loads the supplied CSV files, reruns the temporal comparisons, refits the selected model on all January–October labels, fills the validation template by load_id and predicts every fixed December input. The dependency lock and local rerun tables identify the environment used for the packaged reproduction.')
    table(['Deliverable / check', 'Expected result'], [
        ['validation_predictions.csv', 'Exactly load_id,predicted_rate; 12,000 rows; template ID order; unique IDs; finite positive rates'],
        ['data/december_chart_inputs.csv', '31 December dates; supplied fixed features retained; finite positive predicted_rate values'],
        ['Official scorer', 'File validation and scorer_results/candidate_december.png'],
        ['Report and result tables', 'Validation design, model comparisons, chart and consolidated supporting CSV tables'],
    ], [2.25, 4.25], 10)
    p('The scorer command, after installing the project dependencies, is:', small=True)
    p('python score.py --predictions validation_predictions.csv\n    --december-predictions data/december_chart_inputs.csv', small=True)
    p('Write the command on one line in a terminal. See the repository README for the training command, environment setup and notebook execution order.', small=True)
    h('Recorded result versus local rerun', 2)
    p('The recorded Colab winner has September–October MAE $96.6475. The packaged local rerun obtains $96.6588, a $0.0113 difference per load, and retains the same winner. The residual-tree models vary slightly across the available environments; the smooth and spline-only fits reproduce the recorded results. I preserve the recorded tables and chart as provenance and label the newly generated results separately.')
    h('What I would monitor next', 2)
    p('I would first track error and underprediction by week, equipment, distance and route, especially the expensive tail and unseen cities. The unlabeled validation set contains 1,447 loads involving eight new cities. Their predicted median rate per mile is $2.139, versus $2.143 for other loads, but that agreement cannot establish accuracy.')
    p('The recorded Dry Van predictions have a median $2.038 per mile versus $2.046 in the labeled history. This is another distribution check, not a test score. Once labels arrive, a new, untouched period should assess the selected model, the transferred probability calibration and whether the current positive bias persists.')

    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    print(output.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('spotter_report.docx'))
    args = parser.parse_args()
    build(args.output, args.image)
