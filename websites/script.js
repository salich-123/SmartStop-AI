
document.addEventListener("DOMContentLoaded", function () {

    // ==========================================
    // 1. HTML ELEMENTS
    // ==========================================

    const startLocationInput = document.getElementById("startLocation");
    const destinationInput = document.getElementById("destination");

    const distanceValue = document.getElementById("distanceValue");
    const distanceStatus = document.getElementById("distanceStatus");

    const searchBtn = document.getElementById("searchBtn");
    const locationBtn = document.getElementById("locationBtn");
    const simulateBtn = document.getElementById("simulateBtn");

    const setAlarmBtn = document.getElementById("setAlarmBtn");
    const cancelAlarmBtn = document.getElementById("cancelAlarmBtn");

    const destinationMode = document.getElementById("destinationMode");
    const busMode = document.getElementById("busMode");
    const stopBusBtn = document.getElementById("stopBusBtn");

    const busStatus = document.getElementById("busStatus");
    const alarmStatus = document.getElementById("alarmStatus");


    // ==========================================
    // 2. STATUS MESSAGES
    // ==========================================

    const toast = document.createElement("div");

    toast.style.cssText = `
        position: fixed;
        bottom: 25px;
        left: 50%;
        transform: translateX(-50%);
        max-width: 90%;
        width: max-content;
        padding: 14px 20px;
        background: #202B23;
        color: #F1EBDD;
        border: 1px solid rgba(198,166,107,0.4);
        border-radius: 12px;
        box-shadow: 0 8px 30px rgba(0,0,0,0.35);
        font-size: 12px;
        line-height: 1.6;
        z-index: 9999;
        display: none;
        text-align: center;
    `;

    document.body.appendChild(toast);

    let toastTimer = null;

    function updateStatus(message) {

        toast.textContent = message;
        toast.style.display = "block";

        if (toastTimer !== null) {
            clearTimeout(toastTimer);
        }

        toastTimer = setTimeout(function () {
            toast.style.display = "none";
        }, 4500);
    }

    function updateBusStatus(message) {
        if (busStatus) busStatus.textContent = message;
    }

    function updateAlarmStatus(message) {
        if (alarmStatus) alarmStatus.textContent = message;
    }

    function updateDistance(distance, message) {

        if (distanceValue) {
            distanceValue.textContent = distance;
        }

        if (distanceStatus) {
            distanceStatus.textContent = message;
        }
    }


    // ==========================================
    // 3. MAP INITIALIZATION
    // ==========================================

    if (typeof L === "undefined") {
        updateStatus("Map library failed to load. Check your internet connection.");
        return;
    }

    const map = L.map("map").setView([20.5937, 78.9629], 5);

    L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        {
            attribution: "Tiles © Esri"
        }
    ).addTo(map);

    setTimeout(function () {
        map.invalidateSize();
    }, 300);

    let userMarker = null;
    let destinationMarker = null;
    let routeLayer = null;

    let startLocation = null;
    let destinationLocation = null;

    let watchId = null;
    let simulationInterval = null;
    let busInterval = null;

    let destinationAlarmActive = false;
    let arrivalAlertTriggered = false;

    let routeCoordinates = [];

    // Road distance variables
    let totalJourneyDistanceMeters = null;
    let remainingRoadDistanceMeters = null;
    let lastRemainingDistanceLocation = null;

    let remainingRouteRequestInProgress = false;
    let lastRemainingRouteRequestTime = 0;

    const busMarkers = [];


    // ==========================================
    // 4. DISTANCE CALCULATION
    // ==========================================

    function calculateDistance(lat1, lon1, lat2, lon2) {

        const earthRadius = 6371000;

        const dLat = (lat2 - lat1) * Math.PI / 180;
        const dLon = (lon2 - lon1) * Math.PI / 180;

        const a =
            Math.sin(dLat / 2) ** 2 +
            Math.cos(lat1 * Math.PI / 180) *
            Math.cos(lat2 * Math.PI / 180) *
            Math.sin(dLon / 2) ** 2;

        const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));

        return earthRadius * c;
    }


    // ==========================================
    // 5. PLACE SEARCH / GEOCODING
    // ==========================================

    async function findPlace(place) {

        const url =
            "https://nominatim.openstreetmap.org/search?format=json&limit=1&countrycodes=in&q=" +
            encodeURIComponent(place);

        const response = await fetch(url);

        if (!response.ok) {
            throw new Error("Location search service unavailable.");
        }

        const data = await response.json();

        if (!data || data.length === 0) {
            throw new Error("Location not found. Try another place.");
        }

        return {
            coordinates: [
                parseFloat(data[0].lat),
                parseFloat(data[0].lon)
            ],
            name: data[0].display_name
        };
    }


    // ==========================================
    // 6. STARTING LOCATION
    // ==========================================

    function updateStartMarker(lat, lon, label) {

        startLocation = [lat, lon];

        if (!userMarker) {

            userMarker = L.marker(startLocation)
                .addTo(map)
                .bindPopup("📍 " + label);

        } else {

            userMarker.setLatLng(startLocation);
            userMarker.setPopupContent("📍 " + label);

        }

        checkDestinationArrival();
    }


    async function searchStartingLocation() {

        const place = startLocationInput.value.trim();

        if (!place) {
            updateStatus("Please enter a starting location.");
            startLocationInput.focus();
            return;
        }

        updateStatus("Finding starting location...");

        try {

            const result = await findPlace(place);

            stopSimulation();

            updateStartMarker(
                result.coordinates[0],
                result.coordinates[1],
                "Starting Location: " + place
            );

            map.setView(result.coordinates, 14);

            updateStatus("Starting location selected: " + place);

            if (destinationLocation) {
                await showRoute();
            }

        } catch (error) {

            console.error(error);
            updateStatus(error.message);

        }
    }


    startLocationInput.addEventListener("keydown", function (event) {

        if (event.key === "Enter") {
            searchStartingLocation();
        }

    });


    // ==========================================
    // 7. CURRENT GPS LOCATION
    // ==========================================

    function getCurrentLocation() {

        if (!navigator.geolocation) {
            updateStatus("Your browser does not support GPS location.");
            return;
        }

        updateStatus("Requesting your current GPS location...");

        navigator.geolocation.getCurrentPosition(

            async function (position) {

                const lat = position.coords.latitude;
                const lon = position.coords.longitude;

                stopSimulation();

                startLocationInput.value = "My Current Location";

                updateStartMarker(lat, lon, "Your Current Location");

                map.setView([lat, lon], 15);

                updateStatus("Your current location detected successfully!");

                if (watchId === null) {

                    watchId = navigator.geolocation.watchPosition(

                        function (newPosition) {

                            const newLat = newPosition.coords.latitude;
                            const newLon = newPosition.coords.longitude;

                            updateStartMarker(
                                newLat,
                                newLon,
                                "Your Current Location"
                            );

                        },

                        function (error) {
                            updateStatus("GPS tracking error: " + error.message);
                        },

                        {
                            enableHighAccuracy: true,
                            maximumAge: 5000,
                            timeout: 15000
                        }
                    );
                }

                if (destinationLocation) {
                    await showRoute();
                }

            },

            function (error) {

                updateStatus("Unable to get location: " + error.message);

            },

            {
                enableHighAccuracy: true,
                timeout: 15000,
                maximumAge: 0
            }
        );
    }

    locationBtn.addEventListener("click", getCurrentLocation);


    // ==========================================
    // 8. DESTINATION SEARCH
    // ==========================================

    async function searchDestination() {

        const place = destinationInput.value.trim();

        if (!place) {
            updateStatus("Please enter a destination first.");
            destinationInput.focus();
            return;
        }

        updateStatus("Searching for destination...");

        try {

            const result = await findPlace(place);

            destinationLocation = result.coordinates;

            destinationAlarmActive = false;
            arrivalAlertTriggered = false;

            totalJourneyDistanceMeters = null;
            remainingRoadDistanceMeters = null;
            lastRemainingDistanceLocation = null;

            updateAlarmStatus("No active arrival alarm.");

            if (destinationMarker) {
                map.removeLayer(destinationMarker);
            }

            destinationMarker = L.marker(destinationLocation)
                .addTo(map)
                .bindPopup("🎯 Destination: " + place)
                .openPopup();

            updateStatus("Destination found successfully!");

            if (!startLocation && startLocationInput.value.trim()) {

                await searchStartingLocation();

            } else if (startLocation) {

                await showRoute();

            } else {

                map.setView(destinationLocation, 14);

                updateDistance(
                    "-- km",
                    "Now enter a starting location or use your current GPS location."
                );

                updateStatus(
                    "Destination found! Please select your starting location."
                );

            }

        } catch (error) {

            console.error(error);
            updateStatus(error.message);

        }
    }

    searchBtn.addEventListener("click", searchDestination);

    destinationInput.addEventListener("keydown", function (event) {

        if (event.key === "Enter") {
            searchDestination();
        }

    });


    // ==========================================
    // 9. ROUTE AND DISTANCE CALCULATION
    // ==========================================

    async function showRoute() {

        if (!startLocation || !destinationLocation) {
            return;
        }

        updateStatus("Calculating your route and distance...");

        try {

            const routeStart = [...startLocation];

            const url =
                "https://router.project-osrm.org/route/v1/driving/" +
                routeStart[1] + "," + routeStart[0] + ";" +
                destinationLocation[1] + "," + destinationLocation[0] +
                "?overview=full&geometries=geojson";

            const response = await fetch(url);

            if (!response.ok) {
                throw new Error("Route service unavailable.");
            }

            const data = await response.json();

            if (!data.routes || data.routes.length === 0) {
                throw new Error("No driving route found for these locations.");
            }

            const route = data.routes[0];

            routeCoordinates = route.geometry.coordinates.map(function (point) {
                return [point[1], point[0]];
            });

            if (routeLayer) {
                map.removeLayer(routeLayer);
            }

            routeLayer = L.polyline(routeCoordinates, {
                color: "#83A98A",
                weight: 6,
                opacity: 0.95
            }).addTo(map);

            map.fitBounds(routeLayer.getBounds(), {
                padding: [40, 40]
            });

            // Save the actual total road distance
            totalJourneyDistanceMeters = route.distance;

            // If the alarm is not active, initialize remaining distance
            if (!destinationAlarmActive) {

                remainingRoadDistanceMeters = route.distance;
                lastRemainingDistanceLocation = routeStart;

            }

            const distanceKm = (route.distance / 1000).toFixed(2);
            const durationMin = Math.round(route.duration / 60);

            updateDistance(
                distanceKm + " km",
                "Estimated driving time: " + durationMin + " minutes."
            );

            updateStatus(
                "Route ready! Distance: " + distanceKm +
                " km | Estimated time: " + durationMin + " minutes."
            );

        } catch (error) {

            console.error(error);

            updateDistance(
                "-- km",
                "Unable to calculate road distance. Please try again."
            );

            updateStatus("Unable to calculate route: " + error.message);

        }
    }


    // ==========================================
    // 10. ARRIVAL ALARM
    // ==========================================

    function playAlarmSound() {

        try {

            const AudioContext =
                window.AudioContext || window.webkitAudioContext;

            if (!AudioContext) return;

            const audioContext = new AudioContext();
            const oscillator = audioContext.createOscillator();
            const gain = audioContext.createGain();

            oscillator.connect(gain);
            gain.connect(audioContext.destination);

            oscillator.type = "sine";
            oscillator.frequency.value = 880;

            gain.gain.setValueAtTime(0.3, audioContext.currentTime);

            gain.gain.exponentialRampToValueAtTime(
                0.01,
                audioContext.currentTime + 1
            );

            oscillator.start();
            oscillator.stop(audioContext.currentTime + 1);

            oscillator.onended = function () {
                audioContext.close();
            };

        } catch (error) {
            console.log("Audio could not play:", error);
        }
    }


    // Fetch road distance from current GPS location to destination
    async function updateRemainingRoadDistance() {

        if (
            !destinationAlarmActive ||
            !startLocation ||
            !destinationLocation ||
            remainingRouteRequestInProgress
        ) {
            return;
        }

        remainingRouteRequestInProgress = true;
        lastRemainingRouteRequestTime = Date.now();

        const requestStart = [...startLocation];
        const requestDestination = [...destinationLocation];

        try {

            const url =
                "https://router.project-osrm.org/route/v1/driving/" +
                requestStart[1] + "," + requestStart[0] + ";" +
                requestDestination[1] + "," + requestDestination[0] +
                "?overview=false";

            const response = await fetch(url);

            if (!response.ok) {
                throw new Error("Road distance service unavailable.");
            }

            const data = await response.json();

            if (!data.routes || data.routes.length === 0) {
                throw new Error("Unable to calculate remaining road distance.");
            }

            if (!destinationAlarmActive) {
                return;
            }

            const locationChanged = calculateDistance(
                requestStart[0],
                requestStart[1],
                startLocation[0],
                startLocation[1]
            );

            const destinationChanged =
                requestDestination[0] !== destinationLocation[0] ||
                requestDestination[1] !== destinationLocation[1];

            // Accept only a result calculated for a sufficiently recent GPS position
            if (locationChanged < 50 && !destinationChanged) {

                remainingRoadDistanceMeters = data.routes[0].distance;
                lastRemainingDistanceLocation = requestStart;

            }

        } catch (error) {

            console.error("Remaining road distance error:", error);

            updateAlarmStatus(
                "🔔 Alarm active. Updating road distance..."
            );

        } finally {

            remainingRouteRequestInProgress = false;

        }

        if (destinationAlarmActive) {
            checkDestinationArrival();
        }
    }


    function checkDestinationArrival() {

        if (
            !destinationAlarmActive ||
            arrivalAlertTriggered ||
            !startLocation ||
            !destinationLocation
        ) {
            return;
        }

        // Use the same road distance as the total journey distance initially
        if (remainingRoadDistanceMeters === null) {

            remainingRoadDistanceMeters = totalJourneyDistanceMeters;
            lastRemainingDistanceLocation = [...startLocation];

        }

        if (remainingRoadDistanceMeters === null) {

            updateAlarmStatus("🔔 Calculating road distance...");
            return;

        }

        // Check GPS movement from the last road-distance calculation
        const movedDistance = lastRemainingDistanceLocation
            ? calculateDistance(
                lastRemainingDistanceLocation[0],
                lastRemainingDistanceLocation[1],
                startLocation[0],
                startLocation[1]
            )
            : 0;

        // Recalculate only after meaningful movement
        if (
            movedDistance >= 25 &&
            !remainingRouteRequestInProgress &&
            Date.now() - lastRemainingRouteRequestTime >= 5000
        ) {

            updateRemainingRoadDistance();

        }

        const distance = remainingRoadDistanceMeters;

        // Trigger alarm within 500 metres
        if (distance <= 500) {

            arrivalAlertTriggered = true;
            destinationAlarmActive = false;

            playAlarmSound();

            updateAlarmStatus(
                "🔔 You are within 500 metres of your destination!"
            );

            updateStatus("You are near your destination!");

            alert("🔔 SmartStop AI: You are near your destination!");

        } else {

            updateAlarmStatus(
                "🔔 Alarm active. Distance remaining: " +
                (distance / 1000).toFixed(2) + " km."
            );

        }
    }


    setAlarmBtn.addEventListener("click", async function () {

        if (!destinationLocation) {
            updateStatus("Please search and select a destination first.");
            return;
        }

        if (!startLocation) {
            updateStatus("Please select your starting location first.");
            return;
        }

        // Make sure the total road distance is available
        if (totalJourneyDistanceMeters === null) {

            await showRoute();

        }

        if (totalJourneyDistanceMeters === null) {

            updateStatus("Unable to activate alarm. Please calculate your route first.");
            return;

        }

        arrivalAlertTriggered = false;
        destinationAlarmActive = true;

        // Initially, remaining distance must equal total road distance
        remainingRoadDistanceMeters = totalJourneyDistanceMeters;
        lastRemainingDistanceLocation = [...startLocation];

        updateAlarmStatus("🔔 Arrival alarm activated!");

        updateStatus("Arrival alarm activated successfully!");

        checkDestinationArrival();
    });


    function cancelAlarm(showMessage = true) {

        destinationAlarmActive = false;
        arrivalAlertTriggered = false;

        remainingRoadDistanceMeters = null;
        lastRemainingDistanceLocation = null;

        updateAlarmStatus("Arrival alarm cancelled.");

        if (showMessage) {
            updateStatus("Arrival alarm cancelled.");
        }
    }

    cancelAlarmBtn.addEventListener("click", function () {
        cancelAlarm(true);
    });


    // ==========================================
    // 11. GPS SIMULATION
    // ==========================================

    function stopSimulation() {

        if (simulationInterval !== null) {
            clearInterval(simulationInterval);
            simulationInterval = null;
        }
    }


    simulateBtn.addEventListener("click", function () {

        if (!routeCoordinates || routeCoordinates.length < 2) {
            updateStatus("Please select starting location and destination first.");
            return;
        }

        if (simulationInterval !== null) {
            updateStatus("GPS simulation is already running.");
            return;
        }

        let index = 0;

        updateStatus("GPS simulation started. Moving along your route...");

        simulationInterval = setInterval(function () {

            if (index >= routeCoordinates.length) {

                stopSimulation();

                startLocation = [...destinationLocation];

                if (userMarker) {
                    userMarker.setLatLng(startLocation);
                }

                map.setView(startLocation, 15);

                checkDestinationArrival();

                updateStatus("GPS simulation completed. Destination reached!");

                return;
            }

            const point = routeCoordinates[index];

            startLocation = [point[0], point[1]];

            if (!userMarker) {

                userMarker = L.marker(startLocation)
                    .addTo(map)
                    .bindPopup("📍 Simulated Current Location");

            } else {

                userMarker.setLatLng(startLocation);

            }

            map.panTo(startLocation);

            checkDestinationArrival();

            if (arrivalAlertTriggered) {
                stopSimulation();
                return;
            }

            index++;

        }, 1000);

    });


    // ==========================================
    // 12. BUS TRACKING
    // ==========================================

    async function loadLiveBuses() {

        const feedUrl =
            "https://maps.reclaim.city/mapsv2/rt/vehicle_positions.json";

        try {

            const response = await fetch(feedUrl);

            if (!response.ok) {
                throw new Error("Bus feed is currently unavailable.");
            }

            const data = await response.json();

            let vehicles = [];

            if (Array.isArray(data)) {
                vehicles = data;
            } else if (data && Array.isArray(data.features)) {
                vehicles = data.features;
            } else if (data && Array.isArray(data.entity)) {
                vehicles = data.entity;
            }

            if (vehicles.length === 0) {
                updateBusStatus("No bus positions are currently available in the feed.");
                return;
            }

            busMarkers.forEach(function (marker) {
                map.removeLayer(marker);
            });

            busMarkers.length = 0;

            let validCount = 0;

            const busIcon = L.divIcon({
                html: '<div style="font-size:28px;">🚌</div>',
                className: "bus-map-icon",
                iconSize: [35, 35],
                iconAnchor: [17, 17]
            });

            vehicles.forEach(function (vehicle) {

                let lat;
                let lon;
                let busName = "Live Bus";

                if (vehicle.geometry && vehicle.geometry.coordinates) {

                    lon = vehicle.geometry.coordinates[0];
                    lat = vehicle.geometry.coordinates[1];

                    busName =
                        vehicle.properties?.vehicle?.id ||
                        vehicle.properties?.id ||
                        busName;

                } else if (vehicle.vehicle && vehicle.vehicle.position) {

                    lat = vehicle.vehicle.position.latitude;
                    lon = vehicle.vehicle.position.longitude;

                    busName =
                        vehicle.vehicle.vehicle?.label ||
                        vehicle.vehicle.vehicle?.id ||
                        busName;

                } else if (vehicle.position) {

                    lat = vehicle.position.latitude;
                    lon = vehicle.position.longitude;

                } else if (
                    vehicle.latitude != null &&
                    vehicle.longitude != null
                ) {

                    lat = vehicle.latitude;
                    lon = vehicle.longitude;

                }

                lat = Number(lat);
                lon = Number(lon);

                if (
                    Number.isFinite(lat) &&
                    Number.isFinite(lon) &&
                    lat >= -90 && lat <= 90 &&
                    lon >= -180 && lon <= 180
                ) {

                    const marker = L.marker([lat, lon], {
                        icon: busIcon
                    })
                    .addTo(map)
                    .bindPopup("🚌 " + busName);

                    busMarkers.push(marker);
                    validCount++;

                }

            });

            if (validCount > 0) {

                updateBusStatus(
                    "🚌 Bus tracking active. " + validCount +
                    " bus positions received. Community feed may be delayed."
                );

            } else {

                updateBusStatus(
                    "Bus feed received, but no supported vehicle locations were found."
                );

            }

        } catch (error) {

            console.error("Bus feed error:", error);

            updateBusStatus(
                "Live bus data unavailable. The community feed may be offline or block browser access."
            );

        }
    }


    busMode.addEventListener("click", function () {

        destinationMode.classList.remove("active");
        busMode.classList.add("active");

        if (busInterval !== null) {
            clearInterval(busInterval);
        }

        updateBusStatus("Connecting to Chennai bus feed...");

        loadLiveBuses();

        busInterval = setInterval(loadLiveBuses, 20000);

    });


    stopBusBtn.addEventListener("click", function () {

        if (busInterval !== null) {
            clearInterval(busInterval);
            busInterval = null;
        }

        busMarkers.forEach(function (marker) {
            map.removeLayer(marker);
        });

        busMarkers.length = 0;

        busMode.classList.remove("active");
        destinationMode.classList.add("active");

        updateBusStatus("Bus tracking stopped.");

        updateStatus("Bus tracking stopped.");

    });


    destinationMode.addEventListener("click", function () {

        destinationMode.classList.add("active");
        busMode.classList.remove("active");

        if (busInterval !== null) {
            clearInterval(busInterval);
            busInterval = null;
        }

        busMarkers.forEach(function (marker) {
            map.removeLayer(marker);
        });

        busMarkers.length = 0;

        updateBusStatus("Bus tracking is not active.");

        updateStatus("Destination navigation mode selected.");

    });


    // ==========================================
    // 13. INITIAL STATUS
    // ==========================================

    updateBusStatus("Bus tracking is not active.");

    updateAlarmStatus("No active arrival alarm.");

    updateDistance(
        "-- km",
        "Enter your starting location and destination."
    );

    updateStatus(
        "SmartStop AI is ready! Enter your journey details."
    );

    console.log("SmartStop AI initialized successfully.");

});
