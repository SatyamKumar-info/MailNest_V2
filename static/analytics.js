/**
 * MailNest - Analytics charts powered by Chart.js.
 */

document.addEventListener('DOMContentLoaded', function() {
    if (!window.Chart || !window.MailNestAnalytics) {
        return;
    }

    const chartData = window.MailNestAnalytics;
    const colors = {
        spam: '#C76A5B',
        ham: '#6B8F71',
        amber: '#DCA86A',
        brown: '#2D2A26',
        muted: 'rgba(45, 42, 38, 0.12)'
    };

    Chart.defaults.font.family = "'Inter', sans-serif";
    Chart.defaults.color = '#6F665D';

    renderPieChart(chartData.pieChart, colors);
    renderBarChart(chartData.barChart, colors);
    renderLineChart(chartData.lineChart, colors);
});

function renderPieChart(data, colors) {
    const canvas = document.getElementById('spamHamPieChart');
    if (!canvas) return;

    new Chart(canvas, {
        type: 'pie',
        data: {
            labels: data.labels,
            datasets: [{
                data: data.values,
                backgroundColor: [colors.spam, colors.ham],
                borderColor: '#FFFFFF',
                borderWidth: 3
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom'
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const total = context.dataset.data.reduce((sum, value) => sum + value, 0);
                            const value = context.parsed || 0;
                            const percentage = total ? ((value / total) * 100).toFixed(1) : 0;
                            return `${context.label}: ${value} (${percentage}%)`;
                        }
                    }
                }
            }
        }
    });
}

function renderBarChart(data, colors) {
    const canvas = document.getElementById('suspiciousWordsBarChart');
    if (!canvas) return;

    new Chart(canvas, {
        type: 'bar',
        data: {
            labels: data.labels,
            datasets: [{
                label: 'Occurrences',
                data: data.values,
                backgroundColor: colors.amber,
                borderColor: colors.brown,
                borderWidth: 1,
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    grid: {
                        display: false
                    }
                },
                y: {
                    beginAtZero: true,
                    ticks: {
                        precision: 0
                    },
                    grid: {
                        color: colors.muted
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                }
            }
        }
    });
}

function renderLineChart(data, colors) {
    const canvas = document.getElementById('spamTrendLineChart');
    if (!canvas) return;

    new Chart(canvas, {
        type: 'line',
        data: {
            labels: data.labels,
            datasets: [{
                label: 'Spam detections',
                data: data.values,
                borderColor: colors.spam,
                backgroundColor: 'rgba(199, 106, 91, 0.14)',
                pointBackgroundColor: colors.spam,
                pointBorderColor: '#FFFFFF',
                pointBorderWidth: 2,
                pointRadius: 4,
                tension: 0.35,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    ticks: {
                        precision: 0
                    },
                    grid: {
                        color: colors.muted
                    }
                },
                x: {
                    grid: {
                        display: false
                    }
                }
            },
            plugins: {
                legend: {
                    display: false
                }
            }
        }
    });
}
