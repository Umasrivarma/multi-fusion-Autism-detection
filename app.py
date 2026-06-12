import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import sqlite3
from datetime import datetime

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image, ImageTk
import timm

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# ================= DEVICE =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================================
# MODEL ARCHITECTURES (FROM YOUR TRAINING CODE)
# =====================================================

# ---- Survey ----
class TabTransformer(nn.Module):
    def __init__(self, input_dim=20):
        super().__init__()
        self.fc1 = nn.Linear(input_dim,64)
        self.fc2 = nn.Linear(64,32)
        self.fc3 = nn.Linear(32,1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self,x):
        x=self.relu(self.fc1(x))
        x=self.relu(self.fc2(x))
        return self.sigmoid(self.fc3(x))


# ---- Routine TCN ----
class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1,16,kernel_size=3,padding=1)
        self.conv2 = nn.Conv1d(16,32,kernel_size=3,padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(32,1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self,x):
        x=self.relu(self.conv1(x))
        x=self.relu(self.conv2(x))
        x=self.pool(x).squeeze(-1)
        return self.sigmoid(self.fc(x))


# ---- Fusion ----
class FusionTransformer(nn.Module):
    def __init__(self,input_dim=3):
        super().__init__()
        self.fc1=nn.Linear(input_dim,128)
        self.fc2=nn.Linear(128,64)
        self.fc3=nn.Linear(64,1)
        self.relu=nn.ReLU()
        self.sigmoid=nn.Sigmoid()

    def forward(self,x):
        x=self.relu(self.fc1(x))
        x=self.relu(self.fc2(x))
        return self.sigmoid(self.fc3(x))


# ================= LOAD MODELS =================

survey_model = TabTransformer().to(device)
survey_model.load_state_dict(torch.load("survey_model.pth", map_location=device))
survey_model.eval()

routine_model = TCN().to(device)
routine_model.load_state_dict(torch.load("routine_model.pth", map_location=device))
routine_model.eval()

facial_model = timm.create_model(
    "vit_tiny_patch16_224",
    pretrained=False,
    num_classes=7
).to(device)
facial_model.load_state_dict(torch.load("facial_vit_model.pth", map_location=device))
facial_model.eval()
fusion_model = FusionTransformer(input_dim=37826).to(device)
fusion_model.load_state_dict(torch.load("fusion_model1.pth", map_location=device))
fusion_model.eval()


# ================= DATABASE =================
def init_db():
    conn = sqlite3.connect("carenet.db")
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS autism_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        child_name TEXT,
        parent_name TEXT,
        age TEXT,
        gender TEXT,
        survey_score REAL,
        routine_score REAL,
        facial_score REAL,
        final_risk REAL,
        risk_level TEXT,
        explanation TEXT,
        recommendation TEXT,
        date TEXT
    )
    """)
    conn.commit()
    conn.close()

init_db()

# ================= GLOBAL =================
user={}
survey_answers=[]
routine_answers=[]
face_path=None
completed={"survey":False,"routine":False,"facial":False}

BG="#0f172a"; CARD="#111827"; TEXT="#e5e7eb"
BTN="#2563eb"; ACCENT="#22c55e"

# ================= GUI =================
root=tk.Tk()
root.title("CareNet – Autism Screening System")
root.geometry("1200x900")
root.configure(bg=BG)

tk.Label(root,text="CareNet – Autism Screening System",
         font=("Segoe UI",22,"bold"),
         bg=BG,fg=TEXT).pack(pady=15)

login_frame=tk.LabelFrame(root,text="Child Information",
                          bg=CARD,fg=TEXT,padx=30,pady=20)
login_frame.pack(fill="x",padx=60)

entries={}
def add_field(label):
    row=tk.Frame(login_frame,bg=CARD)
    row.pack(fill="x",pady=5)
    tk.Label(row,text=label,width=18,bg=CARD,fg=TEXT).pack(side="left")
    e=tk.Entry(row)
    e.pack(side="left",fill="x",expand=True)
    entries[label]=e

add_field("Child Name")
add_field("Age")
add_field("Parent Name")

row=tk.Frame(login_frame,bg=CARD)
row.pack(fill="x",pady=5)
tk.Label(row,text="Gender",width=18,bg=CARD,fg=TEXT).pack(side="left")
gender_cb=ttk.Combobox(row,values=["Male","Female","Other"])
gender_cb.pack(side="left",fill="x",expand=True)

def submit_login():
    user["child"]=entries["Child Name"].get()
    user["age"]=entries["Age"].get()
    user["parent"]=entries["Parent Name"].get()
    user["gender"]=gender_cb.get()
    login_frame.pack_forget()
    module_frame.pack(pady=20)

tk.Button(login_frame,text="Continue",bg=BTN,fg="white",
          command=submit_login).pack(pady=10)

module_frame=tk.Frame(root,bg=BG)
frames={}

def show_frame(f):
    for frm in frames.values():
        frm.pack_forget()
    f.pack(fill="x",padx=60,pady=10)

def check_predict():
    if all(completed.values()):
        predict_btn.pack(pady=20)

for n in ["Survey","Facial","Routine"]:
    tk.Button(module_frame,text=n,width=15,bg=BTN,fg="white",
              command=lambda x=n:show_frame(frames[x.lower()])
    ).pack(side="left",padx=8)

# QUESTIONS
survey_qs=["Avoids eye contact","Delayed speech","Does not respond when called",
"Prefers to play alone","Repeats words or actions",
"Difficulty understanding feelings","Limited facial expressions",
"Rarely shares interests","Difficulty making friends",
"Unusual reaction to sounds"]

routine_qs=["Difficulty with daily routine changes","Repeats same actions",
"Needs fixed sleep schedule","Needs fixed eating habits",
"Gets upset with small changes","Strong resistance to change",
"Prefers same activities","Repetitive body movements"]

# Survey Frame
survey=tk.LabelFrame(root,text="Survey",bg=CARD,fg=TEXT)
frames["survey"]=survey
survey_vars = []

survey_vars = []

for i, q in enumerate(survey_qs):

    v = tk.IntVar(value=0)

    cb = tk.Checkbutton(
    survey,
    text=q,
    variable=v,
    bg=CARD,
    fg=TEXT,
    selectcolor="#1e293b",   # dark checkbox box
    activebackground=CARD,
    activeforeground=TEXT,
    indicatoron=True
)

    cb.pack(anchor="w", pady=3)

    survey_vars.append(v)

    

def submit_survey():
    survey_answers[:] = [v.get() for v in survey_vars]

    completed["survey"] = True

    messagebox.showinfo(
        "Submitted",
        "Survey uploaded successfully"
    )

    check_predict()
tk.Button(survey,text="Submit Survey",bg=ACCENT,fg="black",
          command=submit_survey).pack()

# ================= FACIAL SECTION =================

# ⭐ GLOBAL TRANSFORM (IMPORTANT — fixes NameError)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

facial = tk.LabelFrame(
    root,
    text="Facial Input",
    bg=CARD,
    fg=TEXT
)
frames["facial"] = facial

# preview label
img_label = tk.Label(facial, bg=CARD)
img_label.pack(pady=10)


# ---------- UPLOAD FUNCTION ----------
def upload_face():
    global face_path

    file = filedialog.askopenfilename(
        title="Select Image or Video",
        filetypes=[
            ("Media Files", "*.jpg *.webp *.jpeg *.png *.bmp *.mp4 *.avi *.mov"),
            ("All Files", "*.*")
        ]
    )

    if file:
        face_path = file

        # show preview only for images
        if file.lower().endswith((".jpg",".webp", ".jpeg", ".png", ".bmp")):
            img = Image.open(file).resize((150,150))
            p = ImageTk.PhotoImage(img)

            img_label.config(image=p, text="")
            img_label.image = p

        else:
            img_label.config(
                text="Video uploaded successfully",
                fg="white",
                bg=CARD,
                image=""
            )

        completed["facial"] = True

        messagebox.showinfo(
            "Submitted",
            "Facial media uploaded successfully"
        )

        check_predict()


# ---------- UPLOAD BUTTON ----------
tk.Button(
    facial,
    text="Upload Image / Video",
    bg=BTN,
    fg="white",
    command=upload_face
).pack(pady=10)
# Routine
routine=tk.LabelFrame(root,text="Routine",bg=CARD,fg=TEXT)
frames["routine"]=routine
routine_vars=[]
# Meaning of routine values (0–4)
tk.Label(
    routine,
    text="0 = Never   1 = Rarely   2 = Sometimes   3 = Often   4 = Always",
    bg=CARD,
    fg=TEXT,
    font=("Segoe UI", 10, "italic")
).pack(pady=5)
for q in routine_qs:
    row=tk.Frame(routine,bg=CARD)
    row.pack(fill="x")
    tk.Label(row,text=q,width=45,anchor="w",
             bg=CARD,fg=TEXT).pack(side="left")
    cb=ttk.Combobox(row,values=[0,1,2,3,4],width=5)
    cb.pack(side="left")
    routine_vars.append(cb)

def submit_routine():
    routine_answers[:] = [int(cb.get()) for cb in routine_vars]

    completed["routine"] = True

    messagebox.showinfo(
        "Submitted",
        "Routine data uploaded successfully"
    )

    check_predict()
tk.Button(routine,text="Submit Routine",bg=ACCENT,fg="white",
          command=submit_routine).pack()

# ================= PREDICT =================
predict_btn=tk.Button(root,text="Predict Autism",
                      bg=ACCENT,fg="white",
                      font=("Segoe UI",14,"bold"))
from reportlab.pdfgen import canvas

from reportlab.pdfgen import canvas
def draw_wrapped_text(c, text, x, y, max_width, line_height=16):
    words = text.split()
    line = ""

    for word in words:
        test_line = line + word + " "
        width = c.stringWidth(test_line, "Helvetica", 11)

        if width < max_width:
            line = test_line
        else:
            c.drawString(x, y, line)
            y -= line_height
            line = word + " "

    if line:
        c.drawString(x, y, line)
        y -= line_height

    return y

def download_pdf():

    file_path = filedialog.asksaveasfilename(
        defaultextension=".pdf",
        filetypes=[("PDF files","*.pdf")]
    )

    if not file_path:
        return

    c = canvas.Canvas(file_path)

    # =============================
    # TITLE
    # =============================
    c.setFont("Helvetica-Bold",16)
    c.drawString(50,800,"CARENET Autism Prediction Report")

    c.setFont("Helvetica",12)

    # =============================
    # CHILD DETAILS
    # =============================
    c.drawString(50,770,f"Child Name: {user['child']}")
    c.drawString(50,750,f"Parent Name: {user['parent']}")
    c.drawString(50,730,f"Age: {user['age']}")
    c.drawString(50,710,f"Gender: {user['gender']}")

    c.drawString(50,680,f"Autism Risk: {last_risk}%")
    c.drawString(50,660,f"Risk Level: {last_level}")

    # =============================
    # CHILD IMAGE (RIGHT SIDE)
    # =============================
    if face_path and face_path.lower().endswith(
        (".jpg",".jpeg",".png",".bmp",".webp")
    ):
        c.drawImage(face_path,400,650,width=150,height=150)

    # =============================
    # EXPLANATION (POINTS)
    # =============================
    y = 600
    c.setFont("Helvetica-Bold",12)
    c.drawString(50,y,"Explanation:")
    y -= 20

    c.setFont("Helvetica",11)

    for line in last_explanation.split("\n"):
        if line.strip():
            y = draw_wrapped_text(
            c,
            "• " + line.strip("- "),
            60,
            y,
            500
        )
    # =============================
    # RECOMMENDATIONS (POINTS)
    # =============================
    y -= 10
    c.setFont("Helvetica-Bold",12)
    c.drawString(50,y,"Recommendations:")
    y -= 20

    c.setFont("Helvetica",11)

    for line in last_recommendation.split("\n"):
        if line.strip():
         y = draw_wrapped_text(
            c,
            "• " + line.strip("- "),
            60,
            y,
            500
        )

    # =============================
    # SAVE PDF
    # =============================
    c.save()

    messagebox.showinfo("PDF","PDF saved successfully")
def predict():

    if face_path is None:
        messagebox.showerror("Error","Please upload facial image/video")
        return

    try:
        # ---------- PREPARE INPUTS ----------

        # survey fix (10 → 20 features)
        survey_input = survey_answers.copy()
        while len(survey_input) < 20:
            survey_input.append(0)

        s = torch.tensor(
            [survey_input],
            dtype=torch.float32
        ).to(device)

        r = torch.tensor(
            [routine_answers],
            dtype=torch.float32
        ).unsqueeze(1).to(device)

        img = transform(
            Image.open(face_path).convert("RGB")
        ).unsqueeze(0).to(device)

        # ---------- MODEL INFERENCE ----------
        with torch.no_grad():

            # ---- SURVEY FEATURES ----
            sf = survey_model.relu(survey_model.fc1(s))
            sf = survey_model.relu(survey_model.fc2(sf))

            # ---- ROUTINE FEATURES ----
            x = routine_model.relu(routine_model.conv1(r))
            x = routine_model.relu(routine_model.conv2(x))
            x = routine_model.pool(x).squeeze(-1)
            rf = x

            # ---- FACIAL FEATURES ----
            ff = facial_model.forward_features(img)

            sf = sf.view(sf.size(0), -1)
            rf = rf.view(rf.size(0), -1)
            ff = ff.view(ff.size(0), -1)

            fused = torch.cat([sf, rf, ff], dim=1)

            # match fusion input size
            fused = fused[:, :37826]

            prob = fusion_model(fused).item()

        # ---------- RISK CALIBRATION ----------
        # ----- BASE MODEL RISK -----
            # ===============================
# HYBRID FUSION LOGIC (CORRECTED)
# ===============================

# AI fusion output
        ai_score = prob * 100

# ---- Survey severity ----
        survey_score = (sum(survey_answers) / len(survey_answers)) * 100

# ---- Routine severity ----
# assuming max routine option = 4
        routine_score = (
            sum(routine_answers) /
            (len(routine_answers) * 4)
        ) * 100

# ---- Facial severity ----
# using mean feature activation
        facial_score = torch.sigmoid(ff.mean()).item() * 100

# ---- FINAL HYBRID FUSION ----
        risk = (
    0.50 * survey_score +
    0.25 * routine_score +
    0.15 * facial_score +
    0.10 * ai_score
)

        risk = round(min(risk,100),2)

        # ---------- RISK LEVEL ----------
        if risk < 35:
            level = "Low"
        elif risk < 65:
            level = "Medium"
        else:
            level = "High"

        # =====================================
        # EXPLANATION BASED ON CHILD ACTIVITIES
        # =====================================

        selected_behaviours = []
        for i, val in enumerate(survey_answers):
            if val == 1:
                selected_behaviours.append(survey_qs[i])

        routine_score = sum(routine_answers)

        if len(selected_behaviours) == 0:
            behaviour_text = "No major behavioural concerns selected."
        else:
            behaviour_text = "Observed behaviours: " + ", ".join(selected_behaviours[:4])

        if routine_score > 16:
            routine_text = "Routine analysis shows strong repetitive or rigid activity patterns."
        elif routine_score > 8:
            routine_text = "Some routine irregularities detected."
        else:
            routine_text = "Routine activities appear mostly stable."

        explanation = f"{behaviour_text}\n{routine_text}"

        # =====================================
        # RECOMMENDATIONS
        # =====================================

        if level == "Low":
            recommendation = (
                "Encourage social play, communication activities, "
                "and continue observing developmental milestones."
            )

        elif level == "Medium":
            recommendation = (
                "Moderate autism-related traits detected. "
                "Encourage structured interaction, speech activities, "
                "and CONSULT A DOCTOR for professional assessment."
            )

        else:
            recommendation = (
                "High behavioural risk detected. "
                "Immediate CONSULTATION WITH A DEVELOPMENTAL DOCTOR is recommended. "
                "Provide supportive structured routine and early intervention."
            )

        # =====================================
        # SAVE TO DATABASE
        # =====================================

        conn = sqlite3.connect("carenet.db")
        cur = conn.cursor()

        cur.execute("""
        INSERT INTO autism_results
        (child_name,parent_name,age,gender,
        survey_score,routine_score,facial_score,
        final_risk,risk_level,explanation,recommendation,date)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
        """,(
            user["child"],
            user["parent"],
            user["age"],
            user["gender"],
            sum(survey_answers),
            sum(routine_answers),
            0,
            risk,
            level,
            explanation,
            recommendation,
            datetime.now().strftime("%Y-%m-%d %H:%M")
        ))

        conn.commit()
        conn.close()

        # =====================================
        # RESULT POPUP
        # =====================================

        messagebox.showinfo(
            "Autism Prediction Result",
            f"Risk: {risk}%\n"
            f"Level: {level}\n\n"
            f"Explanation:\n{explanation}\n\n"
            f"Recommendation:\n{recommendation}"
        )

        # enable pdf button after prediction
        global last_risk,last_level,last_explanation,last_recommendation
        last_risk = risk
        last_level = level
        last_explanation = explanation
        last_recommendation = recommendation
        if not pdf_btn.winfo_ismapped():
            pdf_btn.pack(pady=10)
    except Exception as e:
        messagebox.showerror("Predict Error", str(e))
predict_btn.config(command=predict)
# ---------- PDF BUTTON (ADD HERE) ----------
pdf_btn = tk.Button(
    root,
    text="Download PDF Report",
    bg="#2563eb",
    fg="white",
    command=download_pdf
)
root.mainloop()