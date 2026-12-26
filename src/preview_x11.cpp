// Preview window for X11: Linux and other Unix desktops (on Wayland desktops through XWayland),
// with Xlib only. It works like the Win32 window in preview.cpp: the same controls, and the image
// copied 1:1 when the renderer scaled it to the window, stretched while the window is resized.

#include "preview.h"

#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <poll.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// Xlib's default error handler ends the program. A failed request in the preview should not end
// the render, so report the first one and carry on.
int reportXError(Display* dpy, XErrorEvent* e) {
    static bool reported = false;
    if (!reported) {
        char text[256];
        XGetErrorText(dpy, e->error_code, text, sizeof(text));
        std::fprintf(stderr, "\npreview window: X error: %s (request %d)\n", text, (int)e->request_code);
        reported = true;
    }
    return 0;
}

}  // namespace

struct PreviewWindow::Impl {
    Display* dpy = nullptr;
    Window win = 0;
    Visual* visual = nullptr;
    int depth = 0;
    Colormap colormap = 0;
    GC gc = nullptr;
    Atom wmProtocols = 0, wmDelete = 0, netWmName = 0, utf8String = 0;
    bool open = false;
    int dragging = 0;  // 0: no drag, 1: orbit the camera, 2: move the light, 3: pan the camera
    unsigned dragButton = 0;  // the button that started the drag
    int lastX = 0, lastY = 0;
    int width = 0, height = 0;  // client area
    Input input;
    std::vector<uint8_t> frame, stretched;
    int frameW = 0, frameH = 0;

    void draw() {
        if (!open || frame.empty() || width <= 0 || height <= 0) return;
        const uint8_t* pixels = frame.data();
        int w = frameW, h = frameH;
        if (w != width || h != height) {  // only while the window is being resized
            stretched.resize((size_t)width * height * 4);
            for (int y = 0; y < height; ++y) {
                const uint8_t* src = frame.data() + (size_t)((long long)y * frameH / height) * frameW * 4;
                uint8_t* dst = stretched.data() + (size_t)y * width * 4;
                for (int x = 0; x < width; ++x)
                    std::memcpy(dst + (size_t)x * 4, src + (size_t)((long long)x * frameW / width) * 4, 4);
            }
            pixels = stretched.data();
            w = width;
            h = height;
        }
        // BGRA bytes are the visual's 0xRRGGBB pixels as little-endian 32-bit words.
        XImage* image = XCreateImage(dpy, visual, (unsigned)depth, ZPixmap, 0,
                                     const_cast<char*>(reinterpret_cast<const char*>(pixels)),
                                     (unsigned)w, (unsigned)h, 32, w * 4);
        if (!image) return;
        image->byte_order = LSBFirst;
        XPutImage(dpy, win, gc, image, 0, 0, 0, 0, (unsigned)w, (unsigned)h);
        image->data = nullptr;  // the pixels belong to frame or stretched
        XDestroyImage(image);
        XFlush(dpy);
    }

    void close() {
        if (win) XDestroyWindow(dpy, win);
        win = 0;
        open = false;
    }

    void handle(const XEvent& e) {
        switch (e.type) {
            case Expose:
                if (e.xexpose.count == 0) draw();
                break;
            case ConfigureNotify:
                if (e.xconfigure.width != width || e.xconfigure.height != height) {
                    width = e.xconfigure.width;
                    height = e.xconfigure.height;
                    input.resized = true;
                }
                break;
            case ButtonPress:
                if (e.xbutton.button <= Button3 && !dragging) {  // left, middle or right
                    const bool light = e.xbutton.button == Button3 || (e.xbutton.state & ShiftMask);
                    dragging = e.xbutton.button == Button2 ? 3 : light ? 2 : 1;
                    dragButton = e.xbutton.button;
                    lastX = e.xbutton.x;
                    lastY = e.xbutton.y;
                } else if (e.xbutton.button == Button4) {  // wheel away from the user
                    input.wheel += 1.0f;
                } else if (e.xbutton.button == Button5) {
                    input.wheel -= 1.0f;
                }
                break;
            case ButtonRelease:
                if (e.xbutton.button == dragButton) dragging = 0;  // another button does not end the drag
                break;
            case MotionNotify:
                if (dragging) {
                    const int d = dragging;
                    (d == 3 ? input.panX : d == 2 ? input.lightDragX : input.dragX) += (float)(e.xmotion.x - lastX);
                    (d == 3 ? input.panY : d == 2 ? input.lightDragY : input.dragY) += (float)(e.xmotion.y - lastY);
                    lastX = e.xmotion.x;
                    lastY = e.xmotion.y;
                }
                break;
            case KeyPress: {
                // The key's own symbol (like the Win32 version's virtual keys) or the one typed,
                // so + works as the =/+ key, a keypad key or a layout's own + key.
                XKeyEvent key = e.xkey;
                const KeySym base = XLookupKeysym(&key, 0);
                KeySym typed = NoSymbol;
                char text[8];
                XLookupString(&key, text, sizeof(text), &typed, nullptr);
                auto is = [&](KeySym s) { return base == s || typed == s; };
                if (is(XK_Escape)) input.quit = true;
                else if (is(XK_s) || is(XK_S)) input.save = true;
                else if (is(XK_r) || is(XK_R)) input.resetView = true;
                else if (is(XK_l) || is(XK_L)) input.resetLight = true;
                else if (is(XK_plus) || is(XK_equal) || is(XK_KP_Add)) input.exposureSteps++;
                else if (is(XK_minus) || is(XK_underscore) || is(XK_KP_Subtract)) input.exposureSteps--;
                break;
            }
            case ClientMessage:  // the window manager's close button
                if (e.xclient.message_type == wmProtocols && (Atom)e.xclient.data.l[0] == wmDelete) close();
                break;
            case DestroyNotify:
                if (e.xdestroywindow.window == win) {
                    win = 0;
                    open = false;
                }
                break;
            default:
                break;
        }
    }
};

PreviewWindow::~PreviewWindow() {
    if (m_ && m_->dpy) {
        if (m_->gc) XFreeGC(m_->dpy, m_->gc);
        if (m_->win) XDestroyWindow(m_->dpy, m_->win);
        if (m_->colormap) XFreeColormap(m_->dpy, m_->colormap);
        XCloseDisplay(m_->dpy);
    }
    delete m_;
}

bool PreviewWindow::create(int width, int height, const char* title) {
    if (m_) return m_->open;
    m_ = new Impl;
    Impl& I = *m_;
    // No X server (a text console, SSH without X forwarding, Wayland without XWayland): no window.
    I.dpy = XOpenDisplay(nullptr);
    if (!I.dpy) {
        const char* name = XDisplayName(nullptr);
        if (name && *name) std::fprintf(stderr, "No preview window: cannot open X display %s.\n", name);
        else std::fprintf(stderr, "No preview window: DISPLAY is not set.\n");
        return false;
    }
    XSetErrorHandler(&reportXError);
    const int screen = DefaultScreen(I.dpy);

    // A true-colour visual whose pixels are the renderer's BGRA bytes: 0xRRGGBB in 32 bits.
    XVisualInfo vi{};
    bool usable = XMatchVisualInfo(I.dpy, screen, 24, TrueColor, &vi) && vi.red_mask == 0xFF0000 &&
                  vi.green_mask == 0xFF00 && vi.blue_mask == 0xFF;
    if (usable) {
        usable = false;
        int count = 0;
        if (XPixmapFormatValues* formats = XListPixmapFormats(I.dpy, &count)) {
            for (int i = 0; i < count; ++i)
                if (formats[i].depth == vi.depth && formats[i].bits_per_pixel == 32) usable = true;
            XFree(formats);
        }
    }
    if (!usable) {
        std::fprintf(stderr, "No preview window: the X display has no 24-bit colour visual.\n");
        XCloseDisplay(I.dpy);
        I.dpy = nullptr;
        return false;
    }
    I.visual = vi.visual;
    I.depth = vi.depth;

    // Client area = image size, shrunk if needed to fit on the screen.
    const double fit = std::min({1.0, 0.9 * DisplayWidth(I.dpy, screen) / width,
                                 0.9 * DisplayHeight(I.dpy, screen) / height});
    I.width = std::max(1, (int)(width * fit));
    I.height = std::max(1, (int)(height * fit));

    const Window root = RootWindow(I.dpy, screen);
    I.colormap = XCreateColormap(I.dpy, root, I.visual, AllocNone);
    XSetWindowAttributes attrs{};
    attrs.colormap = I.colormap;
    attrs.background_pixel = 0;  // black until the first frame
    attrs.border_pixel = 0;
    attrs.event_mask = ExposureMask | StructureNotifyMask | KeyPressMask | ButtonPressMask |
                       ButtonReleaseMask | Button1MotionMask | Button2MotionMask | Button3MotionMask;
    I.win = XCreateWindow(I.dpy, root, 0, 0, (unsigned)I.width, (unsigned)I.height, 0, I.depth, InputOutput,
                          I.visual, CWColormap | CWBackPixel | CWBorderPixel | CWEventMask, &attrs);
    I.gc = XCreateGC(I.dpy, I.win, 0, nullptr);

    // Closing the window sends WM_DELETE_WINDOW rather than cutting the connection.
    I.wmProtocols = XInternAtom(I.dpy, "WM_PROTOCOLS", False);
    I.wmDelete = XInternAtom(I.dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(I.dpy, I.win, &I.wmDelete, 1);
    I.netWmName = XInternAtom(I.dpy, "_NET_WM_NAME", False);
    I.utf8String = XInternAtom(I.dpy, "UTF8_STRING", False);
    // For the window manager: the window takes keyboard focus (for +, -, S, R and Esc), wants the
    // size it was made with, and has a class to match it by.
    XWMHints wmHints{};
    wmHints.flags = InputHint | StateHint;
    wmHints.input = True;
    wmHints.initial_state = NormalState;
    XSizeHints sizeHints{};
    sizeHints.flags = PSize;
    sizeHints.width = I.width;
    sizeHints.height = I.height;
    char name[] = "raycore", cls[] = "RayCore";
    XClassHint classHint{name, cls};
    XSetWMProperties(I.dpy, I.win, nullptr, nullptr, nullptr, 0, &sizeHints, &wmHints, &classHint);

    I.open = true;
    setTitle(title);
    XMapRaised(I.dpy, I.win);
    XFlush(I.dpy);
    return true;
}

bool PreviewWindow::isOpen() const { return m_ && m_->open; }

void PreviewWindow::pump() {
    if (!m_ || !m_->dpy) return;
    while (XPending(m_->dpy) > 0) {
        XEvent e;
        XNextEvent(m_->dpy, &e);
        m_->handle(e);
    }
}

void PreviewWindow::wait(int timeoutMs) {
    if (!m_ || !m_->dpy) return;
    if (XPending(m_->dpy) == 0) {  // nothing queued: sleep until the X server sends something
        pollfd fd{ConnectionNumber(m_->dpy), POLLIN, 0};
        poll(&fd, 1, timeoutMs);
    }
    pump();
}

void PreviewWindow::clientSize(int& width, int& height) const {
    width = height = 0;
    if (!isOpen()) return;
    width = m_->width;
    height = m_->height;
}

void PreviewWindow::present(const uint8_t* bgra, int width, int height) {
    if (!isOpen()) return;
    m_->frame.assign(bgra, bgra + (size_t)width * height * 4);
    m_->frameW = width;
    m_->frameH = height;
    m_->draw();
}

void PreviewWindow::setTitle(const char* title) {
    if (!isOpen()) return;
    XStoreName(m_->dpy, m_->win, title);
    XChangeProperty(m_->dpy, m_->win, m_->netWmName, m_->utf8String, 8, PropModeReplace,
                    reinterpret_cast<const unsigned char*>(title), (int)std::strlen(title));
    XFlush(m_->dpy);
}

PreviewWindow::Input PreviewWindow::takeInput() {
    if (!m_) return Input{};
    const Input in = m_->input;
    m_->input = Input{};
    return in;
}
