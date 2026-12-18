"""Update the report and slides from the verified study."""
import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Image, PageBreak, KeepTogether
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

root = Path(__file__).resolve().parents[1]
study = json.loads((root / "models/study.json").read_text())
models = study["models"]
names = sorted(models, key=lambda n: models[n]["combined"], reverse=True)
winner = names[0]
assert winner == "XGBoost"
rf, xgb = models["Random Forest"], models[winner]
assert "model__threshold" not in rf["parameters"]
notebook = json.loads((root / "02_Models.ipynb").read_text())
for cell in notebook["cells"]:
    if "".join(cell.get("source", [])).strip().endswith("overfitting_df"):
        result = next((o["data"]["text/plain"] for o in cell["outputs"] if "data" in o), None)
        if result:
            output = "".join(result) if isinstance(result, list) else result
            break
else:
    raise ValueError("Missing overfitting output")
import re
train_acc = {}
for name in names:
    line = re.search(r"^\s*\d+\s+" + re.escape(name) + r"\s+([\d.]+)\s+([\d.]+)", output, re.M)
    assert line, name
    train_acc[name] = float(line[1])
pct = lambda n: f"{n*100:.2f}%"
dec = lambda n: f"{n:.4f}"
fmt = lambda n: f"{n:,}"
cv = lambda m, k: f"{m[k]:.4f} ± {m[k+'_sd']:.4f}"
cvp = lambda m, k: f"{m[k]*100:.2f}% ± {m[k+'_sd']*100:.2f}"
params = {
    "Random Forest": "180 trees, depth 35, leaf size 2, max features 0.2, balanced class weights",
    "XGBoost": "700 trees, depth 6, learning rate 0.05, subsample 0.9, min child weight 3, positive class weight 1.4",
    "Decision Tree": "Depth 10, leaf size 5, pruning 0.00002, no class weighting",
    "SVM": "Linear SVM, C = 1, balanced class weights",
    "Naive Bayes": "GaussianNB, variance smoothing = 0.00001",
}
assert rf["parameters"]["model__class_weight"] == "balanced"
assert xgb["parameters"]["model__scale_pos_weight"] == 1.4
config_count = sum(m["configurations"] for m in models.values())
def figure(key):
    return io.BytesIO(base64.b64decode(study["figures"][key]))
def importance_chart():
    f = pd.DataFrame(study["importance"]).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.3, 4.3))
    ax.barh(f.feature.str.replace("_", " ", regex=False), f.importance*100, color="#216869")
    ax.set_xlabel("Relative importance (%)")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="x", alpha=.18)
    fig.tight_layout()
    out = io.BytesIO()
    fig.savefig(out, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out.getvalue()
imp_png = importance_chart()
# Report
ink = colors.HexColor("#17333D")
teal = colors.HexColor("#216869")
muted = colors.HexColor("#52666C")
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="HSHeading", fontName="Helvetica-Bold", fontSize=22, leading=25, textColor=ink, spaceAfter=8))
styles.add(ParagraphStyle(name="HSSub", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=teal, spaceBefore=7, spaceAfter=4))
styles.add(ParagraphStyle(name="HSBody", fontName="Helvetica", fontSize=10, leading=13, textColor=ink, spaceAfter=5))
styles.add(ParagraphStyle(name="HSSmall", fontName="Helvetica", fontSize=8.5, leading=11, textColor=muted, spaceAfter=4))
styles.add(ParagraphStyle(name="HSCell", fontName="Helvetica", fontSize=8.7, leading=11, textColor=ink))
styles.add(ParagraphStyle(name="HSCellHead", fontName="Helvetica-Bold", fontSize=8.7, leading=11, textColor=colors.white))
story = []
def p(s, style="HSBody"):
    story.append(Paragraph(s, styles[style]))
def sub(s): p(s, "HSSub")
def heading(s): p(s, "HSHeading")
def table(rows, widths):
    data = [[Paragraph(str(x), styles["HSCellHead" if i==0 else "HSCell"]) for x in row] for i,row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),teal),("VALIGN",(0,0),(-1,-1),"TOP"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#F1F6F5"),colors.white]),
        ("BOTTOMPADDING",(0,0),(-1,-1),4),("TOPPADDING",(0,0),(-1,-1),4),
        ("LINEBELOW",(0,-1),(-1,-1),.6,colors.HexColor("#C9D8D8"))
    ]))
    story.extend([t,Spacer(1,5)])
def pic(buf,w,h):
    from PIL import Image as PILImage
    with PILImage.open(buf) as im:
        iw,ih=im.size
    buf.seek(0)
    scale=min(w/iw,h/ih)
    story.append(Image(buf,width=iw*scale,height=ih*scale))
def new(): story.append(PageBreak())
heading("HotelSense")
p("Hotel Booking Cancellation Prediction","HSSub")
p("An-Najah National University | Machine Learning (10672311) | Fall 2026","HSSmall")
sub("Project idea")
p("A late cancellation can leave a hotel with an empty room. We compare five models and provide an interactive Flask website to explore the data, train or load models and predict cancellations before arrival.")
sub("Dataset and cleaning")
p("The Hotel Booking Demand dataset includes 119,390 bookings from a city hotel and a resort hotel in Portugal, with arrivals from July 2015 to August 2017. The target is is_canceled: 1 means canceled or no-show; 0 means kept.")
p("We excluded final status and its date because they reveal the answer. We also removed assigned room, booking changes, waiting days and parking. We set special requests aside during duplicate checking, then restored the value from the retained original row.")
table([["Stage","Rows","Kept","Canceled","Cancel rate"],["Original","119,390","75,166","44,224","37.04%"],["Valid records","119,208","75,010","44,198","37.08%"],["Cleaned","84,209","60,766","23,443","27.84%"]],[105,85,85,85,95])
p("We removed 182 records with invalid guest counts or daily rates outside 0 to 1,000 euros. Among valid original records, 31,980 rows were exact matches; removing selected fields and preparing totals produced 3,019 further matches. We removed 34,999 matching rows in total. Without a booking ID, identical rows are not proof of identical reservations. The drop in cancellation rate is an important limitation.")
sub("Features and exploration")
p("We calculated total nights, total guests, booking and arrival day numbers and weekdays. The cleaned dataset has 31 input features. EDA examines missing values, target balance, cancellation rates, numeric distributions and correlations.")
pic(figure("rate_deposit_type"),420,110)
p("Cancellation rates by deposit type. Some groups are small, so these associations do not prove causation.","HSSmall")
new()
heading("Training the models")
sub("Train and test sets")
table([["Partition","Kept","Canceled","Total"],["Training (70%)","42,536","16,410","58,946"],["Test (30%)","18,230","7,033","25,263"]],[130,105,105,115])
p("We used a stratified 70/30 split with random_state = 42. Both partitions retain about 27.84% cancellations.")
sub("Preprocessing")
p("Agent and company IDs are treated as categories, with 0 for missing IDs. The pipeline uses median imputation for numeric values, Unknown for missing categories, and one-hot encoding. Categories appearing fewer than 100 times are grouped. StandardScaler is used for Linear SVM; the other models retain their numeric scales.")
sub("Cross-validation and tuning")
p("All five models use the same five stratified training folds. Imputation, encoding and scaling are fitted within each fold. GridSearchCV tries "+str(config_count)+" configurations overall. We select the highest average of mean validation accuracy and mean cancellation F1, then fit each selected pipeline on all training rows.")
table([["Model","Trials","Selected parameters"]]+[[n,models[n]["configurations"],params[n]] for n in names],[102,48,305])
p("Random Forest uses the ordinary classifier prediction rule; the previous custom cutoff was removed. GaussianNB keeps the original smoothing grid. The final test rows are not used by GridSearchCV.","HSSmall")
sub("Model saving")
p("All five fitted pipelines are stored as joblib files. The web_export.py helper writes the verified metrics and figures to models/study.json. The website loads the saved pipelines without retraining.")
new()
heading("Model results")
p("Validation values are mean ± standard deviation across five folds. Precision, recall and F1 refer to the canceled class.")
table([["Model","CV accuracy","CV F1","Test accuracy","Test F1"]]+[[n,cv(models[n],"cv_accuracy"),cv(models[n],"cv_f1"),pct(models[n]["test_accuracy"]),pct(models[n]["test_f1"])] for n in names],[97,99,99,80,80])
sub("Precision, recall and ROC AUC")
table([["Model","Precision","Recall","ROC AUC"]]+[[n,pct(models[n]["test_precision"]),pct(models[n]["test_recall"]),dec(models[n]["test_auc"])] for n in names],[140,105,105,105])
sub("Confusion matrix counts")
table([["Model","True kept","False alarms","Missed","True canceled"]]+[[n]+[fmt(models[n]["counts"][k]) for k in ["TN","FP","FN","TP"]] for n in names],[107,87,87,87,87])
sub("Selected model")
p(f"<b>XGBoost</b> achieved the highest combined CV score ({dec(xgb['combined'])}) compared with Random Forest ({dec(rf['combined'])}). Random Forest had the highest test accuracy ({pct(rf['test_accuracy'])}) and test F1 ({pct(rf['test_f1'])}), but the selection criterion is validation performance, not the test set.")
p("A classifier that always predicts kept would reach about 72.16% accuracy but zero cancellation recall and F1. GaussianNB detects cancellations despite its lower accuracy.","HSSmall")
new()
heading("Understanding the results")
sub("ROC curves")
pic(figure("roc_all"),455,185)
p(f"XGBoost achieved the highest ROC AUC ({dec(xgb['test_auc'])}). ROC compares true positive and false positive rates as the decision threshold varies; this does not mean that a custom cutoff was used for final classification.")
sub("Generalization and overfitting")
table([["Model","Train accuracy","CV accuracy","Gap (pp)"]]+[[n,pct(train_acc[n]),pct(models[n]["cv_accuracy"]),f"{(train_acc[n]-models[n]['cv_accuracy'])*100:.2f}"] for n in ["Random Forest","XGBoost"]],[135,105,105,110])
p("The forest has a larger training-to-validation gap, suggesting stronger overfitting. XGBoost also shows a gap, but its validation score was slightly higher under our combined criterion.")
sub("Feature importance for XGBoost")
pic(io.BytesIO(imp_png),455,150)
p("Online travel agency market segment, agent indicators and country appear among the most important encoded inputs. These are relative split-gain importances, not evidence that a feature causes cancellation.","HSSmall")
new()
heading("Website and limitations")
sub("Interactive website")
p("HotelSense runs on Render. Users can explore the two hotel groups, choose a classifier, load a saved pipeline or train a new one, inspect validation and test results, view confusion matrices and ROC curves, and edit booking details to obtain a prediction.")
p("The published study results remain fixed when a user trains a temporary model. The saved result file and fitted pipelines were regenerated together and verified by the project checks.")
sub("Limitations")
p("There is no unique booking ID. Some matching records may describe separate real bookings. Duplicate removal changed the class balance, and similar bookings can still appear in both partitions. Our evaluation applies to the retained data.")
p("The original dataset uses the day before arrival as its reference. Special requests and other booking details can change after reservation. Some bookings may already have been canceled when recorded. We cannot claim prediction performance at the moment of initial booking.")
p("The same test partition was used in earlier experiments. Although it was excluded from the current grid search, it is not an untouched independent test. Future validation should use new bookings and only inputs available at the intended prediction time.")
sub("Conclusion")
p(f"We selected XGBoost using the mean of validation accuracy and F1. It correctly identified {fmt(xgb['counts']['TP'])} of 7,033 cancellations and reached {pct(xgb['test_accuracy'])} test accuracy. Random Forest achieved slightly higher test accuracy and F1, but had a larger overfitting gap. Both models are useful for comparison; neither is validated for production booking-time decisions.")
sub("References and project links")
for title,url in [
 ("Original study","https://doi.org/10.1016/j.dib.2018.11.126"),
 ("Dataset","https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand"),
 ("GitHub","https://github.com/mahmoud2sofan/Hotel"),
 ("Website","https://hotelsense.onrender.com")
]:
    p(f'<b>{title}</b> - <link href="{url}" color="#216869">{url}</link>',"HSSmall")
def footer(c,d):
    c.setStrokeColor(colors.HexColor("#D4E1DF"))
    c.line(54,40,558,40)
    c.setFont("Helvetica",8)
    c.setFillColor(muted)
    c.drawString(54,26,"HotelSense | Machine Learning")
    c.drawRightString(558,26,str(d.page))
report = root/"HotelSense_Report.pdf"
SimpleDocTemplate(str(report),pagesize=(612,792),leftMargin=54,rightMargin=54,topMargin=32,bottomMargin=47,title="HotelSense | Hotel Booking Cancellation Prediction",author="HotelSense").build(story,onFirstPage=footer,onLaterPages=footer)
# Presentation: retain original cover and introduction (slides 1-6), update the rest.
ppt = root/"HotelSense_Presentation.pptx"
prs = Presentation(ppt)
assert len(prs.slides) == 16
W,H=prs.slide_width,prs.slide_height
# Work in normalized 13.333 x 7.5 coordinates to keep the original slide dimensions.
def X(v): return int(W*v/13.333)
def Y(v): return int(H*v/7.5)
def rgb(h): return RGBColor.from_string(h)
INK="17333D"; TEAL="216869"; MUTED="52666C"; LIGHT="E9F1EF"; WHITE="FFFFFF"
def textbox(slide,text,x,y,w,h,size=22,bold=False,color=INK):
    shp=slide.shapes.add_textbox(X(x),Y(y),X(w),Y(h))
    tf=shp.text_frame
    tf.clear()
    tf.word_wrap=True
    tf.margin_left=tf.margin_right=Pt(0)
    tf.margin_top=tf.margin_bottom=Pt(0)
    for i,line in enumerate(text.split("\n")):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.text=line
        p.font.name="Aptos"
        p.font.size=Pt(size)
        p.font.bold=bold
        p.font.color.rgb=rgb(color)
        p.space_after=Pt(8)
    return shp
def rect(slide,x,y,w,h,color):
    shp=slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,X(x),Y(y),X(w),Y(h))
    shp.fill.solid();shp.fill.fore_color.rgb=rgb(color)
    shp.line.fill.background()
    return shp
def prepare(i,title,subtitle=""):
    slide=prs.slides[i-1]
    for sh in list(slide.shapes):
        e=sh._element
        e.getparent().remove(e)
    fill=slide.background.fill;fill.solid();fill.fore_color.rgb=rgb(WHITE)
    rect(slide,0,0,13.333,.12,TEAL)
    textbox(slide,title,.62,.42,12.1,.82,32,True)
    if subtitle: textbox(slide,subtitle,.65,1.25,12.0,.66,17,color=MUTED)
    rect(slide,.65,7.03,12.03,.018,"C9D8D8")
    textbox(slide,"HOTELSENSE  /  MACHINE LEARNING",.65,7.13,10,.25,10,True,MUTED)
    textbox(slide,f"{i:02}",12.15,7.1,.5,.3,10,True,MUTED)
    return slide
def sltable(slide,rows,x,y,w,h,widths=None,fontsize=17):
    sh=slide.shapes.add_table(len(rows),len(rows[0]),X(x),Y(y),X(w),Y(h))
    t=sh.table
    if widths:
        for col,v in zip(t.columns,widths): col.width=X(v)
    for i,row in enumerate(rows):
        for j,val in enumerate(row):
            c=t.cell(i,j)
            c.text=str(val)
            c.margin_left=c.margin_right=Pt(7)
            c.margin_top=c.margin_bottom=Pt(4)
            c.vertical_anchor=MSO_ANCHOR.MIDDLE
            c.fill.solid();c.fill.fore_color.rgb=rgb(TEAL if i==0 else LIGHT if i%2==1 else WHITE)
            for p in c.text_frame.paragraphs:
                p.font.name="Aptos";p.font.size=Pt(fontsize)
                p.font.bold=i==0 or j==0
                p.font.color.rgb=rgb(WHITE if i==0 else INK)
    return sh
def slpic(slide,data,x,y,w,h):
    from PIL import Image as PILImage
    b=io.BytesIO(data) if isinstance(data,bytes) else data
    with PILImage.open(b) as im: iw,ih=im.size
    b.seek(0)
    scale=min(X(w)/iw,Y(h)/ih)
    width,height=int(iw*scale),int(ih*scale)
    slide.shapes.add_picture(b,X(x)+(X(w)-width)//2,Y(y)+(Y(h)-height)//2,width=width,height=height)
def callout(slide,label,value,note,x,y,w):
    rect(slide,x,y,w,2.1,LIGHT)
    textbox(slide,label,x+.2,y+.2,w-.4,.45,17,True,TEAL)
    textbox(slide,value,x+.2,y+.67,w-.4,.72,33,True)
    textbox(slide,note,x+.2,y+1.43,w-.4,.55,15,color=MUTED)
# Slide 3: refine the original wording without changing its layout.
for sh in prs.slides[2].shapes:
    if sh.has_text_frame:
        for par in sh.text_frame.paragraphs:
            for run in par.runs:
                if "We then removed 34,999 repeated rows." in run.text:
                    run.text=run.text.replace("We then removed 34,999 repeated rows.","We then removed 34,999 matching rows.")
                if "Without booking IDs" in run.text:
                    run.text="Without booking IDs we cannot prove that matching rows are the same reservation."
s=prepare(7,"How we tuned the five models",f"GridSearchCV compared {config_count} configurations on the same five folds. Selection uses mean CV accuracy and F1.")
sltable(s,[["Model","Trials","Selected parameters"]]+[[n,models[n]["configurations"],params[n]] for n in names],.65,2,12,4.5,[2.3,1.1,8.6],17)
s=prepare(8,"Choosing the best model","The winner is selected on validation, not on the test set.")
callout(s,"XGBoost",dec(xgb["combined"]),"Highest combined CV score",.65,2,5.85)
callout(s,"Random Forest",dec(rf["combined"]),"Second-highest combined CV score",6.8,2,5.85)
textbox(s,"Combined CV score = (mean CV accuracy + mean CV F1) / 2",.75,4.55,11.8,.7,25,True,TEAL)
textbox(s,"Random Forest uses balanced class weights and its ordinary prediction rule. No custom cancellation cutoff is used.",.75,5.4,11.8,1,20)
s=prepare(9,"XGBoost led by a narrow margin",f"Combined validation score: XGBoost {dec(xgb['combined'])}, Random Forest {dec(rf['combined'])}.")
sltable(s,[["Model","CV accuracy","CV F1","Test accuracy","Test F1"]]+[[n,cvp(models[n],"cv_accuracy"),cvp(models[n],"cv_f1"),pct(models[n]["test_accuracy"]),pct(models[n]["test_f1"])] for n in names],.65,2,12,4.15,[2.3,2.6,2.6,2.25,2.25],17)
textbox(s,"CV values show mean ± standard deviation in percentage points. Random Forest has the highest test accuracy and F1.",.65,6.3,12,.5,15,color=MUTED)
s=prepare(10,"What did XGBoost get wrong?","Confusion matrix on the 25,263 test bookings")
c=xgb["counts"]
callout(s,"Test accuracy",pct(xgb["test_accuracy"]),f"{fmt(c['TN']+c['TP'])} correct predictions",.65,2,5.4)
textbox(s,f"It caught {pct(xgb['test_recall'])} of cancellations and had {pct(xgb['test_precision'])} precision.\n{fmt(c['FP'])} false alarms and {fmt(c['FN'])} missed cancellations.",.8,4.45,5.1,1.9,22)
sltable(s,[["Actual","Pred. kept","Pred. canceled"],["Kept",fmt(c["TN"]),fmt(c["FP"])],["Canceled",fmt(c["FN"]),fmt(c["TP"])]],6.35,2.3,6.3,2.7,[2.1,2.1,2.1],19)
s=prepare(11,"ROC curves and test results","XGBoost has the highest ROC AUC. Random Forest has the highest test F1.")
slpic(s,figure("roc_all"),.55,1.95,6.35,4.9)
sltable(s,[["Model","Precision","Recall","AUC"]]+[[n,pct(models[n]["test_precision"]),pct(models[n]["test_recall"]),dec(models[n]["test_auc"])] for n in names],7.0,2.1,5.65,4.25,[1.7,1.35,1.35,1.25],13)
s=prepare(12,"Compare the two strongest models","Random Forest scored slightly higher on the test set, but XGBoost led on validation.")
sltable(s,[["Metric","Random Forest","XGBoost"],["Combined CV",dec(rf["combined"]),dec(xgb["combined"])],["Test accuracy",pct(rf["test_accuracy"]),pct(xgb["test_accuracy"])],["Test F1",pct(rf["test_f1"]),pct(xgb["test_f1"])],["Missed cancellations",fmt(rf["counts"]["FN"]),fmt(c["FN"])],["False alarms",fmt(rf["counts"]["FP"]),fmt(c["FP"])]],.65,2,12,4.35,[4,4,4],19)
s=prepare(13,"What mattered most to XGBoost?","Relative average gain from splits using each encoded feature.")
slpic(s,imp_png,.55,1.9,7.6,4.95)
textbox(s,"Booking channels",8.45,2.2,4,.5,23,True,TEAL)
textbox(s,"Online travel agency market segment and agent indicators rank highly.\nCountry and deposit indicators also contribute.\nImportance does not prove causation.",8.45,2.85,4,3.7,21)
s=prepare(14,"What the results can tell us","Generalization and limitations")
sltable(s,[["Model","Train acc.","CV acc.","Gap (pp)"]]+[[n,pct(train_acc[n]),pct(models[n]["cv_accuracy"]),f"{(train_acc[n]-models[n]['cv_accuracy'])*100:.2f}"] for n in ["Random Forest","XGBoost"]],.65,2,12,1.65,[3.2,3,3,2.8],18)
textbox(s,"Random Forest has a larger overfitting gap.",.7,3.88,11.8,.5,23,True,TEAL)
textbox(s,"No booking ID: some matching rows could be separate reservations. Removing them changed class balance.\nThe data reflects information before arrival, not necessarily at booking time. We also reused the test split in earlier experiments.",.7,4.58,11.8,2.1,21)
s=prepare(15,"HotelSense on the web","A Flask application deployed on Render.")
for i,(title,detail) in enumerate([("Explore","Choose the hotel group and inspect bookings."),("Train or load","Select one of five classifiers or load a saved joblib pipeline."),("Evaluate","Compare CV and test metrics, ROC and feature importance."),("Predict","Edit booking inputs and see the predicted class.")]):
    x=.65+(i%2)*6.15;y=2+(i//2)*1.75
    rect(s,x,y,5.85,1.55,LIGHT)
    textbox(s,title,x+.2,y+.14,5.45,.45,22,True,TEAL)
    textbox(s,detail,x+.2,y+.69,5.45,.7,18)
a=textbox(s,"hotelsense.onrender.com",.65,5.85,6.05,.65,22,True,TEAL)
a.text_frame.paragraphs[0].runs[0].hyperlink.address="https://hotelsense.onrender.com"
a=textbox(s,"github.com/mahmoud2sofan/Hotel",6.7,5.85,6,.65,20,True,TEAL)
a.text_frame.paragraphs[0].runs[0].hyperlink.address="https://github.com/mahmoud2sofan/Hotel"
s=prepare(16,"Live demo","Open the website and predict a booking using the saved XGBoost pipeline.")
textbox(s,"Choose a test booking\nSelect XGBoost and load the saved pipeline\nPredict and compare with Random Forest\nOpen the evaluation page and discuss the trade-off",.85,2.0,11.4,3.6,26)
a=textbox(s,"Open booking 4 in HotelSense",.85,6.0,11.3,.6,24,True,TEAL)
a.text_frame.paragraphs[0].runs[0].hyperlink.address="https://hotelsense.onrender.com/prediction?sample=4"
prs.save(ppt)
# Structural checks; PDF text is extracted after rendering in the workflow.
check=Presentation(ppt)
assert len(check.slides)==16
alltext="\n".join(sh.text for sl in check.slides for sh in sl.shapes if sh.has_text_frame)
assert "44%" not in alltext and "Random Forest led" not in alltext
assert "XGBoost led by a narrow margin" in alltext
print("Updated report and 16-slide presentation from verified study.")
