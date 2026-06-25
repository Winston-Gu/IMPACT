(() => {
  const videos = document.querySelectorAll(".result-demo video, .demo-card video");

  const formatTime = (seconds) => {
    if (!Number.isFinite(seconds) || seconds < 0) {
      return "0:00";
    }

    const totalSeconds = Math.floor(seconds);
    const minutes = Math.floor(totalSeconds / 60);
    const remainingSeconds = String(totalSeconds % 60).padStart(2, "0");
    return `${minutes}:${remainingSeconds}`;
  };

  const setIcon = (button, iconClass) => {
    button.innerHTML = `<i class="fas ${iconClass}" aria-hidden="true"></i>`;
  };

  videos.forEach((video) => {
    const shell = document.createElement("div");
    shell.className = "custom-video-shell is-paused";

    video.parentNode.insertBefore(shell, video);
    shell.appendChild(video);
    video.controls = false;
    video.setAttribute("playsinline", "");

    const controls = document.createElement("div");
    controls.className = "custom-video-controls";

    const playButton = document.createElement("button");
    playButton.className = "video-control-btn video-play-btn";
    playButton.type = "button";
    playButton.setAttribute("aria-label", "Play video");
    setIcon(playButton, "fa-play");

    const time = document.createElement("span");
    time.className = "video-time";
    time.textContent = "0:00 / 0:00";

    const progress = document.createElement("input");
    progress.className = "video-progress";
    progress.type = "range";
    progress.min = "0";
    progress.max = "1000";
    progress.value = "0";
    progress.step = "1";
    progress.setAttribute("aria-label", "Video progress");

    const muteButton = document.createElement("button");
    muteButton.className = "video-control-btn video-mute-btn";
    muteButton.type = "button";
    muteButton.setAttribute("aria-label", "Mute video");
    setIcon(muteButton, "fa-volume-up");

    const fullscreenButton = document.createElement("button");
    fullscreenButton.className = "video-control-btn video-fullscreen-btn";
    fullscreenButton.type = "button";
    fullscreenButton.setAttribute("aria-label", "Enter fullscreen");
    setIcon(fullscreenButton, "fa-expand");

    controls.append(playButton, time, progress, muteButton, fullscreenButton);
    shell.appendChild(controls);

    const updatePlayState = () => {
      const isPaused = video.paused || video.ended;
      shell.classList.toggle("is-paused", isPaused);
      playButton.setAttribute("aria-label", isPaused ? "Play video" : "Pause video");
      setIcon(playButton, isPaused ? "fa-play" : "fa-pause");
    };

    const updateMuteState = () => {
      const isMuted = video.muted || video.volume === 0;
      muteButton.setAttribute("aria-label", isMuted ? "Unmute video" : "Mute video");
      setIcon(muteButton, isMuted ? "fa-volume-mute" : "fa-volume-up");
    };

    const updateProgress = () => {
      const duration = video.duration || 0;
      const current = video.currentTime || 0;
      const ratio = duration ? current / duration : 0;
      const value = Math.max(0, Math.min(1000, Math.round(ratio * 1000)));

      progress.value = String(value);
      progress.style.setProperty("--progress", `${value / 10}%`);
      time.textContent = `${formatTime(current)} / ${formatTime(duration)}`;
    };

    const seekToRatio = (ratio) => {
      if (!video.duration) {
        return;
      }

      const value = Math.max(0, Math.min(1, ratio));
      video.currentTime = value * video.duration;
      progress.value = String(Math.round(value * 1000));
      updateProgress();
    };

    const seekFromPointer = (event) => {
      const rect = progress.getBoundingClientRect();

      if (!rect.width) {
        return;
      }

      seekToRatio((event.clientX - rect.left) / rect.width);
    };

    const togglePlay = async () => {
      if (video.paused || video.ended) {
        videos.forEach((otherVideo) => {
          if (otherVideo !== video) {
            otherVideo.pause();
          }
        });

        try {
          await video.play();
        } catch (error) {
          updatePlayState();
        }
      } else {
        video.pause();
      }
    };

    playButton.addEventListener("click", togglePlay);
    video.addEventListener("click", togglePlay);

    progress.addEventListener("input", () => {
      seekToRatio(Number(progress.value) / 1000);
    });

    progress.addEventListener("pointerdown", (event) => {
      seekFromPointer(event);

      if (progress.setPointerCapture) {
        progress.setPointerCapture(event.pointerId);
      }
    });

    progress.addEventListener("pointermove", (event) => {
      if (event.buttons !== 1) {
        return;
      }

      seekFromPointer(event);
    });

    muteButton.addEventListener("click", () => {
      video.muted = !video.muted;
      updateMuteState();
    });

    fullscreenButton.addEventListener("click", async () => {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
        return;
      }

      if (shell.requestFullscreen) {
        await shell.requestFullscreen();
      } else if (shell.webkitRequestFullscreen) {
        shell.webkitRequestFullscreen();
      } else if (video.webkitEnterFullscreen) {
        video.webkitEnterFullscreen();
      }
    });

    if (!shell.requestFullscreen && !shell.webkitRequestFullscreen && !video.webkitEnterFullscreen) {
      fullscreenButton.hidden = true;
    }

    video.addEventListener("loadedmetadata", updateProgress);
    video.addEventListener("durationchange", updateProgress);
    video.addEventListener("timeupdate", updateProgress);
    video.addEventListener("play", updatePlayState);
    video.addEventListener("pause", updatePlayState);
    video.addEventListener("ended", updatePlayState);
    video.addEventListener("volumechange", updateMuteState);

    updatePlayState();
    updateMuteState();
    updateProgress();
  });
})();
