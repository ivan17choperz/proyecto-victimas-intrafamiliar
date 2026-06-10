const { createApp, ref, reactive, onMounted, nextTick } = Vue;

createApp({
  setup() {
    const API = "http://localhost:8000/api";
    const cargando = ref(true);
    const error = ref(null);
    const apiOk = ref(false);
    const resumen = ref({});
    const metricas = ref({});
    const resultado = ref(null);
    const prediciendo = ref(false);
    const opciones = reactive({
      departamentos: [],
      sexos: [],
      grupos_edad: [],
    });
    const form = reactive({
      anio: 2025,
      departamento: "",
      sexo: "",
      grupo_edad: "",
    });

    // Chart instances
    const charts = {};

    const fmt = (n) => {
      const num = Number(n);
      if (isNaN(num)) return n;
      return num.toLocaleString("es-CO");
    };

    function destroyChart(id) {
      if (charts[id]) {
        charts[id].destroy();
        delete charts[id];
      }
    }

    const COLORS = [
      "#1e40af",
      "#2563eb",
      "#3b82f6",
      "#60a5fa",
      "#93c5fd",
      "#bfdbfe",
      "#1d4ed8",
      "#1e3a8a",
      "#172554",
      "#dbeafe",
    ];

    function graficoAnio(datos) {
      destroyChart("anio");
      const ctx = document.getElementById("chart-anio");
      if (!ctx || !datos.length) return;
      charts["anio"] = new Chart(ctx, {
        type: "line",
        data: {
          labels: datos.map((d) => d.anio),
          datasets: [
            {
              label: "Casos",
              data: datos.map((d) => d.casos),
              borderColor: "#1e40af",
              backgroundColor: "rgba(30,64,175,0.08)",
              borderWidth: 2.5,
              fill: true,
              tension: 0.4,
              pointBackgroundColor: "#1e40af",
              pointBorderColor: "#fff",
              pointBorderWidth: 2,
              pointRadius: 5,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: { label: (c) => `${fmt(c.parsed.y)} casos` },
            },
          },
          scales: {
            x: { grid: { display: false } },
            y: {
              grid: { color: "rgba(0,0,0,.05)" },
              ticks: { callback: (v) => fmt(v) },
            },
          },
        },
      });
    }

    function graficoSexo(datos) {
      destroyChart("sexo");
      const ctx = document.getElementById("chart-sexo");
      if (!ctx || !datos.length) return;
      const cols = datos.map((d) => {
        const sexo = (d.sexo || "").toString().toUpperCase();
        if (sexo.includes("MUJ") || sexo.includes("FEM")) return "#f43f5e";
        if (sexo.includes("HOM") || sexo.includes("MASC")) return "#2563eb";
        return "#8b5cf6";
      });
      charts["sexo"] = new Chart(ctx, {
        type: "doughnut",
        data: {
          labels: datos.map((d) => `${d.sexo} (${d.porcentaje}%)`),
          datasets: [
            {
              data: datos.map((d) => d.casos),
              backgroundColor: cols,
              borderWidth: 3,
              borderColor: "#fff",
              hoverBorderColor: "#fff",
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "68%",
          plugins: {
            legend: {
              position: "bottom",
              labels: {
                padding: 20,
                font: { size: 13 },
                usePointStyle: true,
              },
            },
            tooltip: {
              callbacks: {
                label: (c) =>
                  `${fmt(datos[c.dataIndex].casos)} casos (${datos[c.dataIndex].porcentaje}%)`,
              },
            },
          },
        },
      });
    }

    function graficoDepartamento(datos) {
      destroyChart("departamento");
      const ctx = document.getElementById("chart-departamento");
      if (!ctx || !datos.length) return;
      const top = datos.slice(0, 10);
      charts["departamento"] = new Chart(ctx, {
        type: "bar",
        data: {
          labels: top.map((d) => d.departamento),
          datasets: [
            {
              label: "Total casos",
              data: top.map((d) => d.casos),
              backgroundColor: top.map((_, i) => COLORS[i] || "#3b82f6"),
              borderRadius: 6,
              borderSkipped: false,
            },
          ],
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: { label: (c) => `${fmt(c.parsed.x)} casos` },
            },
          },
          scales: {
            x: {
              grid: { color: "rgba(0,0,0,.05)" },
              ticks: { callback: (v) => fmt(v) },
            },
            y: { grid: { display: false } },
          },
        },
      });
    }

    function graficoEdad(datos) {
      destroyChart("edad");
      const ctx = document.getElementById("chart-edad");
      if (!ctx || !datos.length) return;
      charts["edad"] = new Chart(ctx, {
        type: "bar",
        data: {
          labels: datos.map((d) => d.grupo_edad),
          datasets: [
            {
              label: "Casos",
              data: datos.map((d) => d.casos),
              backgroundColor: datos.map((d, i) => {
                // Highlight the peak age group
                const max = Math.max(...datos.map((x) => x.casos));
                return d.casos === max ? "#f59e0b" : "#93c5fd";
              }),
              borderRadius: 5,
              borderSkipped: false,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: { label: (c) => `${fmt(c.parsed.y)} casos` },
            },
          },
          scales: {
            x: { grid: { display: false } },
            y: {
              grid: { color: "rgba(0,0,0,.05)" },
              ticks: { callback: (v) => fmt(v) },
            },
          },
        },
      });
    }

    async function cargarTodo() {
      try {
        cargando.value = true;
        error.value = null;

        // Verificar API
        const est = await axios.get(`${API}/estado`);
        apiOk.value = est.data.listo;

        // Cargar todo en paralelo
        const [res, met, anio, dept, sexo, edad, opc] = await Promise.all([
          axios.get(`${API}/resumen`),
          axios.get(`${API}/metricas`),
          axios.get(`${API}/por-anio`),
          axios.get(`${API}/por-departamento`),
          axios.get(`${API}/por-sexo`),
          axios.get(`${API}/por-edad`),
          axios.get(`${API}/opciones`).catch(() => ({ data: {} })),
        ]);

        resumen.value = res.data;
        metricas.value = met.data;
        if (opc.data.departamentos)
          opciones.departamentos = opc.data.departamentos;
        if (opc.data.sexos) opciones.sexos = opc.data.sexos;
        if (opc.data.grupos_edad) opciones.grupos_edad = opc.data.grupos_edad;

        cargando.value = false;

        // Inicializar gráficas tras renderizar el DOM
        await nextTick();
        graficoAnio(anio.data);
        graficoSexo(sexo.data);
        graficoDepartamento(dept.data);
        graficoEdad(edad.data);
      } catch (e) {
        error.value = e.message || "Error desconocido";
        cargando.value = false;
        apiOk.value = false;
      }
    }

    async function predecir() {
      prediciendo.value = true;
      resultado.value = null;
      try {
        const r = await axios.post(`${API}/predecir`, {
          anio: form.anio,
          departamento: form.departamento || null,
          sexo: form.sexo || null,
          grupo_edad: form.grupo_edad || null,
        });
        resultado.value = r.data;
      } catch (e) {
        resultado.value = { error: e.message };
      }
      prediciendo.value = false;
    }

    onMounted(cargarTodo);

    return {
      cargando,
      error,
      apiOk,
      resumen,
      metricas,
      form,
      resultado,
      prediciendo,
      opciones,
      predecir,
      fmt,
    };
  },
}).mount("#app");
