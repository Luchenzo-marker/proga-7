import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

variant=21
plt.rcParams['font.sans-serif']=['Arial','DejaVu Sans','Liberation Sans']
plt.rcParams['axes.unicode_minus']=False
sns.set_theme(style="darkgrid")
df_raw=None
df_work=None
store_combo=None
df_store=None
fig=plt.Figure(figsize=(9,5.5), dpi=100)
canvas=None
current_chart = "line"

def loaddata(filepath='data.csv'):
    global df_raw
    try:
        df_raw=pd.read_csv(filepath)
        messagebox.showinfo("Успех", f"Кол-во строк: {df_raw.shape[0]}, кол-во столбцов: {df_raw.shape[1]}")
        return True
    except Exception as e:
        messagebox.showerror("Ошибка","Не загрузились данные :_(")
        return False

def preprocessdata():
    global df_work, df_store, selected_store, selected_payment
    
    if df_raw is None:
        return None, None
    #приведение типов
    df_work=df_raw.copy()
    if 'ts' in df_work.columns:
        df_work['ts']=pd.to_datetime(df_work['ts'],unit='s')
    if 'store_id' in df_work.columns:
        df_work['store_id']=df_work['store_id'].astype('uint16')
    if 'pay_type' in df_work.columns:
        df_work['pay_type']=df_work['pay_type'].astype('uint8')
    if 'items' in df_work.columns:
        df_work['items']=df_work['items'].astype('uint8')
    if 'amt' in df_work.columns:
        df_work['amt']=df_work['amt'].astype('float32')
    if 'disc' in df_work.columns:
        df_work['disc']=df_work['disc'].astype('float32')
    df_work['net_amount'] = df_work['amt'] - df_work['disc']   # чистая сумма
    # Группы оплаты
    def pay_group(code):
        if 0 <= code <= 20:
            return 'Наличные'
        elif 21 <= code <= 60:
            return 'Карта'
        elif 61 <= code <= 100:
            return 'QR/Мобильные'
        else:
            return 'Прочее'
    df_work['pay_type_group'] = df_work['pay_type'].apply(pay_group)
    #ограничения
    df_work=df_work[df_work['amt']>=0]
    df_work.loc[df_work['items']<1, 'items']=1
    df_work['disc']=df_work['disc'].clip(0,0.8)
    df_work=df_work.dropna(subset=['amt', 'items', 'store_id', 'ts']) #очищаем данные от пропусков NaN

    df_work=df_work.sort_values('ts')
    df_work['moving_sum']=df_work['amt'].rolling(window=100, min_periods=1).sum()#считаем скользящую сумму(доп)
    df_work['amt_diff']=df_work['amt'].diff().fillna(0)#разница между соседними чеками(доп)
    df_work['hour']=df_work['ts'].dt.hour#час покупки(доп)
    df_work['is_discounted']=(df_work['disc']>0).astype(int)#наличие скидки(доп)
    # Фильтр по магазину
    store_val = selected_store.get()
    if store_val != "Все":
        df_work = df_work[df_work['store_id'] == int(store_val)]
    # Фильтр по типу оплаты
    pay_val = selected_payment.get()
    if pay_val != "Все":
        df_work = df_work[df_work['pay_type_group'] == pay_val]

    store_group=df_work.groupby('store_id').agg(total_reven=('amt','sum'), avg_items=('items','mean')).reset_index()
    #avg_items- сред.ко-во товаров в чеке по маазиу. total_reven- общая выручка магазина
    df_store=store_group
    return df_work, df_store

def clear():
    fig.clear()

def plot_line():
    #скользящая сумма чеков по времени(линейная)
    clear()
    ax=fig.add_subplot(111)
    data=df_work.head(5000)
    ax.plot(data['ts'], data['moving_sum'], color='green', linewidth=1)
    ax.set_title('Скользящая сумма чеков')
    ax.set_xlabel('Время')
    ax.set_ylabel('Сумма в рублях')
    fig.autofmt_xdate()#переворачивает подписи
    fig.tight_layout()
    canvas.draw_idle()

def plot_bar():
    #Общая выручка по магазинам(столбчатая)
    clear()
    ax=fig.add_subplot(111)
    store_sort=df_store.sort_values('total_reven',ascending=False).head(20)
    sns.barplot(data=store_sort,x='store_id', y='total_reven',palette='viridis',ax=ax)
    ax.set_title("Общая выручка по магазинам")
    ax.set_xlabel("ID магазина")
    ax.set_ylabel("Общая выручка")
    ax.tick_params(axis='x',rotation=45)
    fig.tight_layout()
    canvas.draw_idle()

def plot_scatter():
    #волатильность(Точечная)
    clear()
    ax=fig.add_subplot(111)
    sample=df_work.head(2000)
    sns.scatterplot(data=sample,x='amt_diff',y='amt',hue='is_discounted',alpha=0.5,ax=ax)
    ax.set_title('Волатильность спроса')
    ax.set_xlabel('Разница с предыдущем')
    ax.set_ylabel('Сумма чека')
    ax.legend(title='Скидка', labels=['Нет','Да'])
    fig.tight_layout()
    canvas.draw_idle()

def plot_heatmap():
    #Тепловая карта
    clear()
    ax=fig.add_subplot(111)
    corr=df_store[['total_reven','avg_items']].corr()
    sns.heatmap(corr,annot=True,cmap='coolwarm',center=0,fmt='.2f',ax=ax)
    ax.set_title('Корреляция выручки и среднего числа товаров')
    ax.set_xticklabels(['Общая выручка','Среднее кол-во товаров'])
    ax.set_yticklabels(['Общая выручка','Среднее кол-во товаров'])
    fig.tight_layout()
    canvas.draw_idle()

def plot_hourly():
    #Гистограмма
    clear()
    ax = fig.add_subplot(111)
    data = df_work['amt']
    label = 'Сумма чека'
    sns.histplot(data=data, bins=30, kde=True, ax=ax, color='steelblue')
    ax.set_title('Распределение сумм чеков')
    ax.set_xlabel(label)
    ax.set_ylabel('Частота (количество чеков)')
    fig.tight_layout()
    canvas.draw_idle()

def refresh():
    global df_work, df_store, current_chart, store_combo
    if df_work is not None:
        stores =sorted(df_work['store_id'].unique())
        store_combo['values'] =["Все"]+[str(s) for s in stores]
        #store_combo.current(0)
    if df_raw is None:
        messagebox.showwarning("Сначала загрузите файл!")
        return
    try:
        df_work, df_store=preprocessdata()
        if current_chart=="line":
            plot_line()
        elif current_chart=="bar":
            plot_bar()
        elif current_chart=="scatter":
            plot_scatter()
        elif current_chart=="heatmap":
            plot_heatmap()
        elif current_chart=="hourly":
            plot_hourly()
        messagebox.showinfo("Успех","Данные успешно обновлены")
    except Exception as e:
        messagebox.showerror("Проблема","Ошибка, не удалось обновить данные")

def export_plot():
    #Экспорт графика в файл
    filepath=filedialog.asksaveasfilename(defaultextension=".png")
    if filepath:
        try:
            fig.savefig(filepath,dpi=300,bbox_inches='tight')
            messagebox.showinfo("Успех","График экспортирован")
        except Exception as e:
            messagebox.showerror("Ошибка","Произошла ошибка")

def set_chart(chart_type):
    #Отрисовка графика
    global current_chart
    current_chart=chart_type
    if df_work is not None and not df_work.empty:
        if chart_type=="line":
            plot_line()
        elif chart_type=="bar":
            plot_bar()
        elif chart_type=="scatter":
            plot_scatter()
        elif chart_type=="heatmap":
            plot_heatmap()
        elif chart_type=="hourly":
            plot_hourly()

def create_dashboard():
    #Создаем главное окно
    global fig, canvas, store_combo, selected_store, selected_payment
    root=tk.Tk()
    root.title("Дашборд, вариант:21")
    root.geometry("1100x750")
    root.configure(bg="#f0f2f5")

    selected_store=tk.StringVar(value="Все")
    selected_payment=tk.StringVar(value="Все")

    #Панель
    ctrl_frame=tk.Frame(root,bg='#e0e0e0',relief=tk.RAISED, bd=2)
    ctrl_frame.pack(fill=tk.X, padx=5,pady=5)

    # Фильтр по магазину
    tk.Label(ctrl_frame, text="Магазин:").pack(side=tk.LEFT, padx=(10,2))
    store_combo=ttk.Combobox(ctrl_frame, textvariable=selected_store, state="readonly",values=["Все"]+[str(i) for i in range(1, 100)])
    store_combo.pack(side=tk.LEFT, padx=2)

    # Фильтр по типу оплаты
    tk.Label(ctrl_frame, text="Оплата:").pack(side=tk.LEFT, padx=(10,2))
    pay_combo=ttk.Combobox(ctrl_frame, textvariable=selected_payment, state="readonly", values=["Все", "Наличные", "Карта", "QR/Мобильные", "Прочее"])
    pay_combo.pack(side=tk.LEFT, padx=2)

    tk.Button(ctrl_frame, text="Применить фильтры", command=refresh).pack(side=tk.LEFT, padx=10)

    #Кнопки графиков
    tk.Button(ctrl_frame,text="Линейный график",command=lambda:set_chart("line"), width=14,bg="#4CAF50", fg="white").pack(side=tk.LEFT,padx=4,pady=4)
    tk.Button(ctrl_frame,text="Столбчатая диаграмма", command=lambda: set_chart("bar"), width=16,bg="#2196F3",fg="white").pack(side=tk.LEFT, padx=4, pady=4)
    tk.Button(ctrl_frame,text="Точечная диаграмма", command=lambda: set_chart("scatter"), width=16, bg="#FF9800", fg="white").pack(side=tk.LEFT, padx=4, pady=4)
    tk.Button(ctrl_frame, text="Тепловая карта", command=lambda: set_chart("heatmap"), width=12,bg="#9C27B0", fg="white").pack(side=tk.LEFT, padx=4, pady=4)
    tk.Button(ctrl_frame, text="Гистограмма", command=lambda: set_chart("hourly"), width=12, bg="#FFC107", fg="black").pack(side=tk.LEFT, padx=4, pady=4)

    #Кнопкки функционал
    tk.Button(ctrl_frame,text="Загрузить данные", command=lambda:loaddata('data.csv'), width=14, bg="#607D8B", fg="white"). pack(side=tk.RIGHT, padx=4, pady=4)
    tk.Button(ctrl_frame, text="Обновить", command=refresh, width=12, bg="#FF5722", fg="white").pack(side=tk.RIGHT, padx=4, pady=4)
    tk.Button(ctrl_frame, text="Экспортировать график", command=export_plot, width=20,bg="#009688", fg="white").pack(side=tk.RIGHT, padx=4, pady=8)

    #Контейнер для графиков
    plot_frame=tk.Frame(root, bg="white", relief=tk.SUNKEN, bd=1)
    plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    #fig Matplotlib
    fig=plt.Figure(figsize=(9,6), dpi=100)
    canvas=FigureCanvasTkAgg(fig, master=plot_frame)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    #Панель инструментовMatplotlib
    toolbar=NavigationToolbar2Tk(canvas,plot_frame)
    toolbar.update()
    toolbar.pack(side=tk.TOP,fill=tk.X)
    #Строка состоянияя
    status_frame=tk.Frame(root, bg="#e0e0e0", relief=tk.SUNKEN, bd=1)
    status_frame.pack(fill=tk.X,side=tk.BOTTOM)
    status_label=tk.Label(status_frame, text="Загрузите данные", bg="#e0e0e0", anchor=tk.W)
    status_label.pack(fill=tk.X, padx=5, pady=2)
    return root,status_label

def main():
    #Создание данных, пердобработка
    global df_work, df_store
    root, status_label=create_dashboard()
    if loaddata('data.csv'):
        status_label.config(text="Данные загружены. Выполняется предобработка")
        
        df_work, df_store=preprocessdata()
        status_label.config(text="Данные готовы")
        plot_line()#Линейный график по умолчанию
    else:
        status_label.config(text="Не удалось загрузить данные")
    root.mainloop()

if __name__=="__main__":
    main()