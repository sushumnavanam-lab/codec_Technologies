import tkinter as tk
from tkinter import messagebox
from tkcalendar import DateEntry
import numpy as np
import joblib

# Load trained model
model = joblib.load("models/stock_price_model.pkl")


# -------------------------
# Predict Function
# -------------------------
def predict_price():
    try:
        open_price = float(entry_open.get())
        high_price = float(entry_high.get())
        low_price = float(entry_low.get())
        volume = float(entry_volume.get())

        input_data = np.array([[open_price, high_price, low_price, volume]])

        prediction = model.predict(input_data)

        result_label.config(
            text=f"Predicted Closing Price : ₹ {prediction[0]:.2f}",
            fg="#2ECC71"
        )

    except ValueError:
        messagebox.showerror(
            "Input Error",
            "Please enter valid numeric values."
        )


# -------------------------
# Reset Function
# -------------------------
def reset_fields():

    entry_open.delete(0, tk.END)
    entry_high.delete(0, tk.END)
    entry_low.delete(0, tk.END)
    entry_volume.delete(0, tk.END)

    result_label.config(
        text="Predicted Closing Price : ₹ 0.00",
        fg="white"
    )


# -------------------------
# Exit Function
# -------------------------
def exit_app():

    if messagebox.askyesno(
            "Exit",
            "Do you want to exit the application?"):
        root.destroy()


# -------------------------
# Main Window
# -------------------------
root = tk.Tk()

root.title("Stock Price Predictor")
root.geometry("550x650")
root.configure(bg="#1E1E2F")
root.resizable(False, False)

# -------------------------
# Heading
# -------------------------
heading = tk.Label(
    root,
    text="Stock Price Predictor",
    bg="#1E1E2F",
    fg="white",
    font=("Arial", 22, "bold")
)

heading.pack(pady=15)

# -------------------------
# Date
# -------------------------
tk.Label(
    root,
    text="Select Date",
    bg="#1E1E2F",
    fg="white",
    font=("Arial", 12)
).pack()

date_entry = DateEntry(
    root,
    width=20,
    background="blue",
    foreground="white",
    date_pattern="dd-mm-yyyy"
)

date_entry.pack(pady=8)

# -------------------------
# Open
# -------------------------
tk.Label(
    root,
    text="Open Price",
    bg="#1E1E2F",
    fg="white",
    font=("Arial", 12)
).pack()

entry_open = tk.Entry(root, width=30)
entry_open.pack(pady=5)

# -------------------------
# High
# -------------------------
tk.Label(
    root,
    text="High Price",
    bg="#1E1E2F",
    fg="white",
    font=("Arial", 12)
).pack()

entry_high = tk.Entry(root, width=30)
entry_high.pack(pady=5)

# -------------------------
# Low
# -------------------------
tk.Label(
    root,
    text="Low Price",
    bg="#1E1E2F",
    fg="white",
    font=("Arial", 12)
).pack()

entry_low = tk.Entry(root, width=30)
entry_low.pack(pady=5)

# -------------------------
# Volume
# -------------------------
tk.Label(
    root,
    text="Volume",
    bg="#1E1E2F",
    fg="white",
    font=("Arial", 12)
).pack()

entry_volume = tk.Entry(root, width=30)
entry_volume.pack(pady=5)

# -------------------------
# Buttons
# -------------------------
button_frame = tk.Frame(root, bg="#1E1E2F")
button_frame.pack(pady=20)

predict_btn = tk.Button(
    button_frame,
    text="Predict",
    width=12,
    bg="#3498DB",
    fg="white",
    font=("Arial", 11, "bold"),
    command=predict_price
)

predict_btn.grid(row=0, column=0, padx=10)

reset_btn = tk.Button(
    button_frame,
    text="Reset",
    width=12,
    bg="#F39C12",
    fg="white",
    font=("Arial", 11, "bold"),
    command=reset_fields
)

reset_btn.grid(row=0, column=1, padx=10)

exit_btn = tk.Button(
    button_frame,
    text="Exit",
    width=12,
    bg="#E74C3C",
    fg="white",
    font=("Arial", 11, "bold"),
    command=exit_app
)

exit_btn.grid(row=0, column=2, padx=10)

# -------------------------
# Result
# -------------------------
result_label = tk.Label(
    root,
    text="Predicted Closing Price : ₹ 0.00",
    bg="#1E1E2F",
    fg="white",
    font=("Arial", 16, "bold")
)

result_label.pack(pady=20)

# -------------------------
# Footer
# -------------------------
footer = tk.Label(
    root,
    text="Machine Learning Project | Stock Price Predictor",
    bg="#1E1E2F",
    fg="#AAAAAA",
    font=("Arial", 10)
)

footer.pack(side="bottom", pady=15)

root.mainloop()